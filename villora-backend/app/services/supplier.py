"""Supplier onboarding, catalogue management, quantity pricing, deterministic matching, and fulfilment."""
from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from bson import ObjectId
from fastapi import HTTPException
from pymongo import ReturnDocument
from pymongo.client_session import ClientSession
from pymongo.database import Database

from .. import auth, db, ledger
from ..models import (
    DeliveryDoc,
    DeliveryStatus,
    MeasurementUnit,
    PaymentDoc,
    PaymentStatus,
    PaymentTx,
    ProductDoc,
    SupplierAssignmentDoc,
    SupplierAssignmentStatus,
    SupplierDoc,
    SupplierPriceTier,
    SupplierProductDoc,
    VerificationStatus,
    hash_pickup_otp,
    paise_to_rupees,
    rupees_to_paise,
    verify_pickup_otp,
)
from . import wallet as wallet_svc
from .onboarding import _serialize

VALID_UNITS = {u.value for u in MeasurementUnit}
DELIVERY_OTP_EXPIRY_HOURS = 72
DELIVERY_OTP_MAX_ATTEMPTS = 5
DELIVERY_OTP_LOCKOUT_SECONDS = 900
SETTLEMENT_COMPLAINT_WINDOW_HOURS = 48


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _next_int_id(d: Database, collection_name: str) -> int:
    last = d[collection_name].find_one({"_id": {"$type": "number"}}, sort=[("_id", -1)], projection={"_id": 1})
    return int(last["_id"]) + 1 if last else 1


def _normalize_unit(raw: str) -> str:
    u = (raw or "").strip().lower()
    aliases = {
        "l": "litre",
        "ltr": "litre",
        "litres": "litre",
        "liters": "litre",
        "liter": "litre",
        "kilogram": "kg",
        "kilograms": "kg",
        "kgs": "kg",
        "quintals": "quintal",
        "qtl": "quintal",
        "tons": "ton",
        "tonne": "ton",
        "tonnes": "ton",
        "grams": "gram",
        "g": "gram",
        "gm": "gram",
        "millilitre": "ml",
        "milliliter": "ml",
        "pieces": "piece",
        "pcs": "piece",
        "packets": "packet",
        "pkt": "packet",
        "boxes": "box",
        "dozens": "dozen",
        "bunches": "bunch",
        "crates": "crate",
        "bags": "bag",
        "packs": "pack",
    }
    norm = aliases.get(u, u)
    if norm not in VALID_UNITS:
        raise HTTPException(422, f"Unsupported unit '{raw}'. Supported units: {', '.join(sorted(VALID_UNITS))}")
    return norm


def resolve_tier_for_qty(tiers: list[dict[str, Any]], qty: float) -> tuple[Optional[dict[str, Any]], Optional[float]]:
    """Resolve the applicable quantity pricing tier for `qty`.

    Supports both bounded ranges (e.g. 1-49, 50-99, 100+) and open-ended breakpoints
    (e.g. 10+, 50+, 100+) by selecting the highest min_qty <= qty within bounds.
    """
    if qty <= 0 or not tiers:
        return None, None
    sorted_tiers = sorted(tiers, key=lambda t: float(t.get("min_qty", t.get("from_qty", 0))))
    matched: Optional[dict[str, Any]] = None
    for t in sorted_tiers:
        lo = float(t.get("min_qty", t.get("from_qty", 0)))
        hi_raw = t.get("max_qty", t.get("to_qty"))
        hi = float(hi_raw) if hi_raw is not None else float("inf")
        if lo <= qty <= hi:
            matched = t
    if not matched:
        return None, None
    price = float(matched.get("price_per_unit", matched.get("price", 0)))
    return matched, price


SUPPORTED_SUPPLIER_CATEGORIES = {"FARMER"}


def is_farmer_supplier(sup: Optional[dict[str, Any]]) -> bool:
    """Return True iff supplier has explicit, valid FARMER categorisation."""
    if not sup:
        return False
    is_cat = sup.get("is_categorised")
    if is_cat is None:
        is_cat = sup.get("isCategorised")
    if is_cat is not True:
        return False
    cat = sup.get("supplier_category")
    if cat is None:
        cat = sup.get("category")
    return isinstance(cat, str) and cat.strip().upper() == "FARMER"


def get_supplier_for_user(d: Database, user: dict[str, Any], *, required: bool = True) -> Optional[dict[str, Any]]:
    sup = None
    if user.get("supplier_id") is not None:
        sup = d.suppliers.find_one({"_id": user["supplier_id"]})
    if not sup:
        sup = d.suppliers.find_one({"user_id": user["_id"]})
    if not sup and required:
        raise HTTPException(404, "Supplier profile not found. Please complete supplier registration.")
    return sup


def register_or_update_supplier(
    d: Database,
    user: dict[str, Any],
    *,
    business_name: str,
    owner_name: str,
    mobile_number: Optional[str],
    address: str,
    village_or_town: str,
    district: str,
    business_category: str,
    products_supplied: list[str],
    available_delivery_locations: list[str],
    serviceable_clusters: list[Any],
    contact_info: Optional[str] = None,
    is_categorised: Optional[bool] = None,
    supplier_category: Optional[str] = None,
) -> dict[str, Any]:
    """Create or update a supplier profile on an existing user account without duplicating users."""
    now = datetime.now(timezone.utc)
    phone = auth.normalize_indian_phone(mobile_number or user["phone"])
    cluster_ids = [auth.parse_entity_id(c) for c in serviceable_clusters] if serviceable_clusters else []
    if not cluster_ids and user.get("village_id") is not None:
        v = d.villages.find_one({"_id": user["village_id"]})
        if v and v.get("cluster_id") is not None:
            cluster_ids = [v["cluster_id"]]
    if not cluster_ids:
        cluster_ids = [1]

    existing = get_supplier_for_user(d, user, required=False)
    if existing:
        updates = {
            "name": business_name.strip(),
            "business_name": business_name.strip(),
            "owner_name": owner_name.strip(),
            "mobile_number": phone,
            "contact_number": phone,
            "contact_info": (contact_info or phone).strip(),
            "address": address.strip(),
            "village_or_town": village_or_town.strip(),
            "district": district.strip(),
            "business_category": business_category.strip(),
            "products_supplied": [p.strip() for p in products_supplied if p.strip()],
            "available_delivery_locations": [loc.strip() for loc in available_delivery_locations if loc.strip()],
            "serviceable_clusters": cluster_ids,
            "updated_at": now,
        }
        if is_categorised is not None:
            updates["is_categorised"] = bool(is_categorised)
        if supplier_category is not None:
            norm_cat = supplier_category.strip().upper()
            if norm_cat not in SUPPORTED_SUPPLIER_CATEGORIES:
                raise HTTPException(422, f"Unsupported supplier category '{supplier_category}'. Supported: {', '.join(sorted(SUPPORTED_SUPPLIER_CATEGORIES))}")
            updates["supplier_category"] = norm_cat
        d.suppliers.update_one({"_id": existing["_id"]}, {"$set": updates})
        sup_doc = d.suppliers.find_one({"_id": existing["_id"]})
    else:
        norm_cat: Optional[str] = None
        if supplier_category is not None and supplier_category.strip():
            norm_cat = supplier_category.strip().upper()
            if norm_cat not in SUPPORTED_SUPPLIER_CATEGORIES:
                raise HTTPException(422, f"Unsupported supplier category '{supplier_category}'. Supported: {', '.join(sorted(SUPPORTED_SUPPLIER_CATEGORIES))}")
        sid = _next_int_id(d, "suppliers")
        model = SupplierDoc(
            _id=sid,
            user_id=user["_id"],
            name=business_name.strip(),
            business_name=business_name.strip(),
            owner_name=owner_name.strip(),
            mobile_number=phone,
            contact_number=phone,
            contact_info=(contact_info or phone).strip(),
            address=address.strip(),
            village_or_town=village_or_town.strip(),
            district=district.strip(),
            business_category=business_category.strip(),
            products_supplied=[p.strip() for p in products_supplied if p.strip()],
            available_delivery_locations=[loc.strip() for loc in available_delivery_locations if loc.strip()],
            serviceable_clusters=cluster_ids,
            verification_status=VerificationStatus.PENDING,
            is_verified=False,
            is_active=True,
            is_categorised=bool(is_categorised) if is_categorised is not None else False,
            supplier_category=norm_cat,
        )
        sup_doc = model.to_mongo()
        d.suppliers.insert_one(sup_doc)
        ledger.append(d, "supplier_registered", {"supplier_id": sid, "user_id": str(user["_id"]), "business_name": business_name.strip()})

    # Attach SUPPLIER capability to the existing user without removing VILLAGER capability
    existing_roles = list(user.get("roles") or [])
    if user.get("role") and user["role"] not in existing_roles:
        existing_roles.append(user["role"])
    if "SUPPLIER" not in existing_roles:
        existing_roles.append("SUPPLIER")
    if "VILLAGER" not in existing_roles:
        existing_roles.append("VILLAGER")

    user_updates: dict[str, Any] = {
        "role": "SUPPLIER",
        "roles": existing_roles,
        "supplier_id": sup_doc["_id"],
        "updated_at": now,
    }
    if not user.get("name") or user.get("name") in ("New Villager", "New Supplier"):
        user_updates["name"] = owner_name.strip()
    d.users.update_one({"_id": user["_id"]}, {"$set": user_updates})
    return _serialize(sup_doc)  # type: ignore[return-value]


def verify_supplier_status(
    d: Database,
    *,
    supplier_id: Any,
    verifier: dict[str, Any],
    status: str,
    notes: Optional[str] = None,
) -> dict[str, Any]:
    sid = auth.parse_entity_id(supplier_id)
    sup = d.suppliers.find_one({"_id": sid})
    if not sup:
        raise HTTPException(404, "Supplier not found")

    target = status.strip().upper()
    if target not in ("VERIFIED", "REJECTED", "SUSPENDED", "PENDING"):
        raise HTTPException(422, "Invalid supplier verification status")

    now = datetime.now(timezone.utc)
    updates: dict[str, Any] = {
        "verification_status": target,
        "is_verified": target == "VERIFIED",
        "verified_by": verifier["_id"],
        "verified_at": now,
        "updated_at": now,
    }
    if target in ("REJECTED", "SUSPENDED") and notes:
        updates["rejection_reason"] = notes.strip()
    d.suppliers.update_one({"_id": sid}, {"$set": updates})
    ledger.append(
        d,
        "supplier_verification_updated",
        {"supplier_id": str(sid), "status": target, "verifier_id": str(verifier["_id"]), "notes": notes},
    )
    return _serialize(d.suppliers.find_one({"_id": sid}))  # type: ignore[return-value]


def _ensure_master_product(
    d: Database,
    *,
    name: str,
    category: str,
    brand: str,
    unit: str,
    shop_price: float,
    description: Optional[str],
    images: list[str],
    serviceable_clusters: list[Any],
) -> Any:
    """Link to an existing master product (same name/brand/unit) or create one for village discovery."""
    existing = d.products.find_one({
        "brand": {"$regex": f"^{brand.strip()}$", "$options": "i"},
        "name_en": {"$regex": f"^{name.strip()}$", "$options": "i"},
        "unit": unit,
    })
    if existing:
        return existing["_id"]

    new_pid = _next_int_id(d, "products")
    slug = f"{category}-{brand}-{name}".lower().replace(" ", "-")[:60]
    p_doc = ProductDoc(
        _id=new_pid,
        catalogue_id=f"{slug}-{new_pid}",
        name_en=name.strip(),
        category=category.strip(),
        brand=brand.strip(),
        unit=unit,
        shop_price=max(1.0, round(shop_price * 1.08, 2)),
        description=description,
        images=images,
        is_active=True,
    ).to_mongo()
    p_doc["available_clusters"] = serviceable_clusters or [1, 2]
    p_doc["product_group"] = name.strip().lower().replace(" ", "-")
    p_doc["group_name_en"] = name.strip()
    d.products.insert_one(p_doc)
    return new_pid


def create_supplier_product(
    d: Database,
    user: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers can only post farm produce via the Farmer Portal.")
    unit = _normalize_unit(payload["unit"])
    tiers_in = payload.get("pricing_tiers") or []
    if tiers_in:
        tiers = [SupplierPriceTier(**t).model_dump() for t in tiers_in]
    elif payload.get("base_price") is not None:
        from . import ml_forecast
        bp = float(payload["base_price"])
        ml_tiers = ml_forecast.build_supplier_tiers_from_ml(
            name=payload.get("name", ""),
            category=payload.get("category") or "",
            base_price=bp,
        )
        tiers_raw = ml_tiers if ml_tiers else [{"min_qty": 1, "max_qty": None, "price_per_unit": bp}]
        tiers = [SupplierPriceTier(**t).model_dump() for t in tiers_raw]
    else:
        raise HTTPException(422, "At least one quantity pricing tier or base_price is required")
    base_price = max(t["price_per_unit"] for t in tiers)

    clusters = [auth.parse_entity_id(c) for c in (payload.get("serviceable_clusters") or sup.get("serviceable_clusters") or [1])]
    product_id = payload.get("product_id")
    if product_id is not None:
        product_id = auth.parse_entity_id(product_id)
        master = d.products.find_one({"_id": product_id})
        if not master:
            raise HTTPException(404, "Referenced master product not found")
        if _normalize_unit(master.get("unit", unit)) != unit:
            raise HTTPException(422, f"Unit mismatch: master product uses '{master.get('unit')}'")
    else:
        product_id = _ensure_master_product(
            d,
            name=payload["name"],
            category=payload.get("category") or "Daily essentials",
            brand=payload.get("brand") or "Standard",
            unit=unit,
            shop_price=base_price,
            description=payload.get("description"),
            images=payload.get("images") or [],
            serviceable_clusters=clusters,
        )

    sp_id = _next_int_id(d, "supplier_products")
    stock = float(payload.get("available_stock", 0))
    model = SupplierProductDoc(
        _id=sp_id,
        supplier_id=sup["_id"],
        user_id=user["_id"],
        product_id=product_id,
        name=payload["name"].strip(),
        name_kn=payload.get("name_kn"),
        category=(payload.get("category") or "Daily essentials").strip(),
        brand=(payload.get("brand") or "Standard").strip(),
        unit=unit,
        description=payload.get("description"),
        images=payload.get("images") or [],
        available_stock=stock,
        reserved_stock=0.0,
        min_order_qty=float(payload.get("min_order_qty", 1)),
        max_supply_qty=float(payload.get("max_supply_qty", 10000)),
        delivery_available=bool(payload.get("delivery_available", True)),
        delivery_fee=float(payload.get("delivery_fee", 0)),
        serviceable_clusters=clusters,
        serviceable_villages=payload.get("serviceable_villages") or sup.get("available_delivery_locations") or [],
        pricing_tiers=[SupplierPriceTier(**t) for t in tiers],
        is_active=bool(payload.get("is_active", True)),
        out_of_stock=stock <= 0 or bool(payload.get("out_of_stock", False)),
    )
    doc = model.to_mongo()
    d.supplier_products.insert_one(doc)
    d.suppliers.update_one({"_id": sup["_id"]}, {"$addToSet": {"supported_products": product_id}})
    return _serialize(doc)  # type: ignore[return-value]


def list_supplier_products(
    d: Database,
    user: dict[str, Any],
    *,
    q: Optional[str] = None,
    category: Optional[str] = None,
    status: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    query: dict[str, Any] = {"supplier_id": sup["_id"]}
    if category and category.lower() != "all":
        query["category"] = category
    if status == "active":
        query["is_active"] = True
        query["out_of_stock"] = {"$ne": True}
    elif status == "inactive":
        query["is_active"] = False
    elif status == "out_of_stock":
        query["out_of_stock"] = True

    rows = list(d.supplier_products.find(query).sort("_id", -1))
    if q and q.strip():
        needle = q.strip().lower()
        rows = [
            r for r in rows
            if needle in f"{r.get('name', '')} {r.get('brand', '')} {r.get('category', '')}".lower()
        ]

    # Mark which products currently have active/pending orders
    active_assignments = list(d.supplier_assignments.find(
        {"supplier_id": sup["_id"], "status": {"$in": ["PENDING_ACCEPTANCE", "ACCEPTED", "IN_DELIVERY"]}},
        {"supplier_product_id": 1},
    ))
    ordered_sp_ids = {a["supplier_product_id"] for a in active_assignments}

    total = len(rows)
    start = max(0, (page - 1) * page_size)
    sliced = rows[start:start + page_size]
    items = []
    for r in sliced:
        item = _serialize(r)
        assert item is not None
        item["has_active_orders"] = r["_id"] in ordered_sp_ids
        items.append(item)
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def update_supplier_product(
    d: Database,
    user: dict[str, Any],
    sp_id_raw: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers can only manage farm produce via the Farmer Portal.")
    sp_id = auth.parse_entity_id(sp_id_raw)
    existing = d.supplier_products.find_one({"_id": sp_id, "supplier_id": sup["_id"]})
    if not existing:
        raise HTTPException(404, "Catalogue product not found")

    patch: dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}
    for field in ("name", "name_kn", "category", "brand", "description", "images", "delivery_available", "delivery_fee", "is_active", "out_of_stock", "min_order_qty", "max_supply_qty", "serviceable_villages"):
        if field in updates and updates[field] is not None:
            patch[field] = updates[field]

    if "unit" in updates and updates["unit"] is not None:
        patch["unit"] = _normalize_unit(updates["unit"])

    if "available_stock" in updates and updates["available_stock"] is not None:
        stock = float(updates["available_stock"])
        if stock < 0:
            raise HTTPException(422, "available_stock cannot be negative")
        patch["available_stock"] = stock
        if "out_of_stock" not in updates:
            patch["out_of_stock"] = stock <= 0

    if "pricing_tiers" in updates and updates["pricing_tiers"] is not None:
        tiers = [SupplierPriceTier(**t).model_dump() for t in updates["pricing_tiers"]]
        if not tiers:
            raise HTTPException(422, "At least one pricing tier is required")
        patch["pricing_tiers"] = sorted(tiers, key=lambda t: t["min_qty"])

    if "serviceable_clusters" in updates and updates["serviceable_clusters"] is not None:
        patch["serviceable_clusters"] = [auth.parse_entity_id(c) for c in updates["serviceable_clusters"]]

    d.supplier_products.update_one({"_id": sp_id}, {"$set": patch})
    return _serialize(d.supplier_products.find_one({"_id": sp_id}))  # type: ignore[return-value]


def delete_supplier_product(d: Database, user: dict[str, Any], sp_id_raw: str) -> dict[str, Any]:
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers can only manage farm produce via the Farmer Portal.")
    assert sup is not None
    sp_id = auth.parse_entity_id(sp_id_raw)
    existing = d.supplier_products.find_one({"_id": sp_id, "supplier_id": sup["_id"]})
    if not existing:
        raise HTTPException(404, "Catalogue product not found")

    active_link = d.supplier_assignments.find_one({
        "supplier_product_id": sp_id,
        "status": {"$in": ["PENDING_ACCEPTANCE", "ACCEPTED", "IN_DELIVERY"]},
    })
    if active_link:
        raise HTTPException(409, "Cannot delete product linked to active or pending orders. Disable it instead.")

    d.supplier_products.delete_one({"_id": sp_id})
    return {"ok": True, "deleted_id": str(sp_id)}


def match_pool_to_supplier(
    d: Database,
    pool_id: Any,
    *,
    exclude_supplier_ids: Optional[list[Any]] = None,
) -> dict[str, Any]:
    """Close/match a village demand pool against verified supplier catalogues deterministically."""
    pid = auth.parse_entity_id(pool_id)
    pool = d.pools.find_one({"_id": pid})
    if not pool:
        raise HTTPException(404, "Pool not found")

    cur_state = str(pool.get("state", "open")).lower()
    if cur_state not in ("open", "target_reached", "extended", "pending_match"):
        raise HTTPException(409, f"Pool cannot be matched from state '{pool.get('state')}'")

    orders = list(d.orders.find({"pool_id": pid, "status": "held"}))
    total_qty = round(sum(float(o["qty"]) for o in orders), 3)
    household_count = len({o.get("family_id") or o["household_id"] for o in orders})

    if total_qty <= 0:
        d.pools.update_one({"_id": pid}, {"$set": {"state": "failed", "updated_at": datetime.now(timezone.utc)}})
        ledger.append(d, "pool_failed", {"pool": pid, "reason": "no_demand"})
        return {"state": "FAILED", "reason": "No active orders in pool"}

    prod = d.products.find_one({"_id": pool["product_id"]}) or {}
    prod_unit = _normalize_unit(prod.get("unit", "unit")) if prod.get("unit") in VALID_UNITS else str(prod.get("unit", "unit")).lower()
    prod_brand = (pool.get("brand") or prod.get("brand") or "Standard").strip().lower()
    prod_name = (prod.get("name_en") or prod.get("name") or "").strip().lower()
    excluded = set(exclude_supplier_ids or [])

    # Also exclude any supplier that already rejected this pool
    for prev in d.supplier_assignments.find({"pool_id": pid, "status": "REJECTED"}, {"supplier_id": 1}):
        excluded.add(prev["supplier_id"])

    candidates: list[tuple[tuple, dict[str, Any]]] = []
    for sp in d.supplier_products.find({"is_active": True, "out_of_stock": {"$ne": True}, "delivery_available": True}):
        if sp["supplier_id"] in excluded:
            continue
        # Product match: exact product_id OR same (brand, name, unit)
        same_pid = sp.get("product_id") == pool["product_id"]
        same_meta = (
            sp.get("brand", "").strip().lower() == prod_brand
            and sp.get("name", "").strip().lower() == prod_name
            and sp.get("unit", "").strip().lower() == prod_unit
        )
        if not (same_pid or same_meta):
            continue
        if sp.get("unit", "").strip().lower() != prod_unit:
            continue
        if float(sp.get("available_stock", 0)) < total_qty:
            continue
        if total_qty < float(sp.get("min_order_qty", 1)) or total_qty > float(sp.get("max_supply_qty", 10000)):
            continue

        sup = d.suppliers.find_one({"_id": sp["supplier_id"]})
        if not sup or not sup.get("is_active", True):
            continue
        is_verified = sup.get("verification_status") == "VERIFIED" or sup.get("is_verified") is True
        if not is_verified:
            continue

        # Coverage check
        clusters = sp.get("serviceable_clusters") or sup.get("serviceable_clusters") or []
        if clusters and pool.get("cluster_id") is not None and pool["cluster_id"] not in clusters:
            continue
        villages = [v.strip().lower() for v in (sp.get("serviceable_villages") or []) if v]
        if villages and pool.get("village") and pool["village"].strip().lower() not in villages:
            continue

        tier, u_price = resolve_tier_for_qty(sp.get("pricing_tiers", []), total_qty)
        if tier is None or u_price is None:
            continue

        delivery_fee = float(sp.get("delivery_fee", 0.0))
        total_amount = round(total_qty * u_price + delivery_fee, 2)
        eff_price = round(total_amount / total_qty, 2)
        if eff_price > float(pool.get("shop_price", eff_price)):
            continue

        score = (
            eff_price,
            -float(sup.get("reliability_score", 100.0)),
            -float(sup.get("rating", 0.0)),
            -int(sup.get("completed_orders", 0)),
            str(sup["_id"]),
        )
        candidates.append((score, {
            "supplier": sup,
            "sp": sp,
            "tier": tier,
            "unit_price": u_price,
            "delivery_fee": delivery_fee,
            "effective_unit_price": eff_price,
            "total_amount": total_amount,
        }))

    now = datetime.now(timezone.utc)
    if not candidates:
        d.pools.update_one({"_id": pid}, {"$set": {"state": "pending_match", "updated_at": now}})
        ledger.append(d, "pool_no_eligible_supplier", {"pool": pid, "total_qty": total_qty})
        return {
            "state": "PENDING_MATCH",
            "pool_id": str(pid),
            "total_qty": total_qty,
            "reason": "No verified supplier currently meets stock, delivery coverage, and price requirements.",
        }

    candidates.sort(key=lambda x: x[0])
    chosen = candidates[0][1]
    sup = chosen["supplier"]
    sp = chosen["sp"]

    aid = _next_int_id(d, "supplier_assignments")
    assignment = SupplierAssignmentDoc(
        _id=aid,
        pool_id=pid,
        supplier_id=sup["_id"],
        supplier_product_id=sp["_id"],
        product_id=pool["product_id"],
        product_name=prod.get("name_en") or prod.get("name") or sp["name"],
        brand=pool.get("brand") or sp.get("brand") or "Standard",
        unit=prod_unit,
        village=pool["village"],
        cluster_id=pool.get("cluster_id"),
        total_qty=total_qty,
        household_count=household_count,
        unit_price=chosen["unit_price"],
        pricing_tier_snapshot=chosen["tier"],
        delivery_fee=chosen["delivery_fee"],
        effective_unit_price=chosen["effective_unit_price"],
        total_amount=chosen["total_amount"],
        status=SupplierAssignmentStatus.PENDING_ACCEPTANCE,
        delivery_deadline=now + timedelta(hours=24),
        settlement_status="PENDING",
        released_amount=0.0,
        pending_amount=chosen["total_amount"],
    ).to_mongo()
    d.supplier_assignments.insert_one(assignment)

    d.pools.update_one(
        {"_id": pid},
        {"$set": {"state": "matched", "matched_assignment_id": aid, "awarded_supplier_id": sup["_id"], "updated_at": now}},
    )
    ledger.append(
        d,
        "supplier_matched",
        {
            "pool": pid,
            "assignment_id": aid,
            "supplier_id": sup["_id"],
            "supplier_name": sup.get("business_name") or sup["name"],
            "total_qty": total_qty,
            "unit_price": chosen["unit_price"],
            "effective_unit_price": chosen["effective_unit_price"],
            "total_amount": chosen["total_amount"],
        },
        related_pool_id=pid,
    )
    return {"state": "MATCHED", "assignment": _serialize(assignment)}


def fail_pool_and_refund(d: Database, pool_id: Any, *, reason: str = "No eligible supplier available") -> dict[str, Any]:
    """Fail a pool cleanly and refund all held orders & payments."""
    pid = auth.parse_entity_id(pool_id)
    pool = d.pools.find_one({"_id": pid})
    if not pool:
        raise HTTPException(404, "Pool not found")
    if str(pool.get("state", "")).lower() in ("settled", "in_delivery", "failed"):
        raise HTTPException(409, f"Cannot fail pool in state '{pool.get('state')}'")

    now = datetime.now(timezone.utc)
    refunded_count = 0
    for o in d.orders.find({"pool_id": pid, "status": {"$in": ["held", "confirmed"]}}):
        if o.get("wallet_reserved"):
            res_p = int(o.get("reserved_paise") or rupees_to_paise(o.get("hold", 0)))
            if res_p > 0:
                wallet_svc.release_reservation_for_order(
                    d,
                    household_id=o["household_id"],
                    user_id=o.get("user_id"),
                    order_id=o["_id"],
                    pool_id=pid,
                    release_paise=res_p,
                    idempotency_key=f"fail-refund-{o['_id']}:release",
                    description=f"Reservation released: Pool #{pid} failed ({reason})",
                )
        d.orders.update_one({"_id": o["_id"], "status": {"$in": ["held", "confirmed"]}}, {"$set": {"refunded": o["hold"], "status": "refunded"}})
        d.payments.update_one(
            {"order_line_id": o["_id"], "status": "held"},
            {
                "$set": {"refunded_amount": o["hold"], "status": "refunded", "updated_at": now},
                "$push": {"transactions": PaymentTx(
                    event="failed_pool_refund",
                    amount=o["hold"],
                    idempotency_key=f"fail-refund-{o['_id']}",
                    note=reason,
                ).model_dump()},
            },
        )
        ledger.append(d, "failed_pool_refund", {"pool": pid, "order_id": str(o["_id"]), "amount": o["hold"]}, related_pool_id=pid, related_order_id=o["_id"])
        refunded_count += 1

    d.supplier_assignments.update_many(
        {"pool_id": pid, "status": "PENDING_ACCEPTANCE"},
        {"$set": {"status": "CANCELLED", "updated_at": now}},
    )
    d.pools.update_one({"_id": pid}, {"$set": {"state": "failed", "updated_at": now}})
    ledger.append(d, "pool_failed", {"pool": pid, "reason": reason, "refunded_orders": refunded_count}, related_pool_id=pid)
    return {"state": "FAILED", "refunded_orders": refunded_count, "reason": reason}


def accept_supplier_assignment(d: Database, user: dict[str, Any], assignment_id_raw: str) -> dict[str, Any]:
    """Supplier accepts a matched pool order: atomically reserves stock, charges orders, refunds excess, creates deliveries."""
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if sup.get("verification_status") != "VERIFIED" and sup.get("is_verified") is not True:
        raise HTTPException(403, "Only verified suppliers can accept live fulfilment requests")

    aid = auth.parse_entity_id(assignment_id_raw)
    assignment = d.supplier_assignments.find_one({"_id": aid, "supplier_id": sup["_id"]})
    if not assignment:
        raise HTTPException(404, "Fulfilment request not found")
    if assignment["status"] != "PENDING_ACCEPTANCE":
        raise HTTPException(409, f"Order is already '{assignment['status']}'")

    qty_needed = float(assignment["total_qty"])
    now = datetime.now(timezone.utc)

    # Atomic stock reservation: prevents negative inventory & concurrent overselling
    updated_sp = d.supplier_products.find_one_and_update(
        {
            "_id": assignment["supplier_product_id"],
            "supplier_id": sup["_id"],
            "available_stock": {"$gte": qty_needed},
        },
        {
            "$inc": {"available_stock": -qty_needed, "reserved_stock": qty_needed},
            "$set": {"updated_at": now},
        },
        return_document=ReturnDocument.AFTER,
    )
    if not updated_sp:
        raise HTTPException(409, "Insufficient available stock to accept this order")
    if float(updated_sp.get("available_stock", 0)) <= 0:
        d.supplier_products.update_one({"_id": updated_sp["_id"]}, {"$set": {"out_of_stock": True}})

    pid = assignment["pool_id"]
    eff_price = float(assignment["effective_unit_price"])
    orders = list(d.orders.find({"pool_id": pid, "status": "held"}))
    pool = d.pools.find_one({"_id": pid}) or {}

    charged_total = 0.0
    for o in orders:
        o_qty = float(o["qty"])
        if float(o["limit_price"]) >= eff_price:
            charge = round(o_qty * eff_price, 2)
            refund = round(float(o["hold"]) - charge, 2)
            d.orders.update_one(
                {"_id": o["_id"], "status": "held"},
                {"$set": {"charged": charge, "refunded": refund, "status": "charged", "unit_price_snapshot": eff_price}},
            )
            txs = [
                PaymentTx(
                    event="payment_charged",
                    amount=charge,
                    idempotency_key=f"charge-{o['_id']}-{aid}",
                    note=f"Charged at agreed supplier price ₹{eff_price}/{assignment['unit']}",
                ).model_dump()
            ]
            if refund > 0:
                txs.append(
                    PaymentTx(
                        event="excess_refunded",
                        amount=refund,
                        idempotency_key=f"refund-{o['_id']}-{aid}",
                        note="Excess hold refunded after supplier confirmation",
                    ).model_dump()
                )
            d.payments.update_one(
                {"order_line_id": o["_id"], "status": "held"},
                {
                    "$set": {"charged_amount": charge, "refunded_amount": refund, "status": "charged", "updated_at": now},
                    "$push": {"transactions": {"$each": txs}},
                },
            )
            ledger.append(
                d,
                "payment_charged",
                {"pool": pid, "order_id": str(o["_id"]), "supplier_id": sup["_id"], "charged": charge, "refunded": refund},
                related_pool_id=pid,
                related_order_id=o["_id"],
            )
            charged_total += charge

            # Create per-household delivery record with hashed pickup OTP
            otp_plain = f"{secrets.randbelow(900000) + 100000}"
            deliv = DeliveryDoc(
                pool_id=pid,
                supplier_id=sup["_id"],
                award_id=aid,
                order_line_id=o["_id"],
                delivery_status=DeliveryStatus.READY_FOR_PICKUP,
                delivery_location=pool.get("village") or assignment["village"],
                expected_delivery_at=assignment.get("delivery_deadline"),
                pickup_otp_hash=hash_pickup_otp(otp_plain),
                otp_expires_at=now + timedelta(hours=DELIVERY_OTP_EXPIRY_HOURS),
            ).to_mongo()
            deliv["household_id"] = o.get("household_id")
            deliv["family_id"] = o.get("family_id")
            deliv["qty"] = o_qty
            deliv["unit"] = assignment["unit"]
            # Store demo OTP for household visibility in villager dashboard (never returned to supplier)
            deliv["pickup_otp_demo"] = otp_plain
            d.deliveries.insert_one(deliv)
        else:
            d.orders.update_one({"_id": o["_id"], "status": "held"}, {"$set": {"refunded": o["hold"], "status": "dropped"}})
            d.payments.update_one(
                {"order_line_id": o["_id"], "status": "held"},
                {"$set": {"refunded_amount": o["hold"], "status": "refunded", "updated_at": now}},
            )

    # Update assignment & pool
    award_summary = {
        "assignment_id": str(aid),
        "supplier_id": sup["_id"],
        "supplier": sup.get("business_name") or sup["name"],
        "unit_price": assignment["unit_price"],
        "delivery_fee": assignment["delivery_fee"],
        "effective": eff_price,
        "effective_unit_price": eff_price,
        "total": round(charged_total or assignment["total_amount"], 2),
        "qty": qty_needed,
    }
    d.supplier_assignments.update_one(
        {"_id": aid},
        {"$set": {"status": "IN_DELIVERY", "accepted_at": now, "updated_at": now}},
    )
    d.pools.update_one(
        {"_id": pid},
        {"$set": {"state": "in_delivery", "award": award_summary, "awarded_supplier_id": sup["_id"], "updated_at": now}},
    )
    ledger.append(
        d,
        "supplier_order_accepted",
        {"pool": pid, "assignment_id": aid, "supplier_id": sup["_id"], "qty": qty_needed, "total_amount": assignment["total_amount"]},
        related_pool_id=pid,
    )
    return {"ok": True, "assignment": _serialize(d.supplier_assignments.find_one({"_id": aid})), "award": award_summary}


def reject_supplier_assignment(
    d: Database,
    user: dict[str, Any],
    assignment_id_raw: str,
    *,
    reason: str = "Supplier declined order",
) -> dict[str, Any]:
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    aid = auth.parse_entity_id(assignment_id_raw)
    assignment = d.supplier_assignments.find_one({"_id": aid, "supplier_id": sup["_id"]})
    if not assignment:
        raise HTTPException(404, "Fulfilment request not found")
    if assignment["status"] != "PENDING_ACCEPTANCE":
        raise HTTPException(409, f"Cannot reject order in status '{assignment['status']}'")

    now = datetime.now(timezone.utc)
    d.supplier_assignments.update_one(
        {"_id": aid},
        {"$set": {"status": "REJECTED", "rejected_at": now, "rejection_reason": reason.strip(), "updated_at": now}},
    )
    pid = assignment["pool_id"]
    d.pools.update_one({"_id": pid}, {"$set": {"state": "pending_match", "updated_at": now}})
    ledger.append(
        d,
        "supplier_order_rejected",
        {"pool": pid, "assignment_id": aid, "supplier_id": sup["_id"], "reason": reason.strip()},
        related_pool_id=pid,
    )
    rematch = match_pool_to_supplier(d, pid, exclude_supplier_ids=[sup["_id"]])
    return {"ok": True, "rejected_assignment_id": str(aid), "rematch": rematch}


def verify_delivery_otp(
    d: Database,
    user: dict[str, Any],
    delivery_id_raw: str,
    otp: str,
) -> dict[str, Any]:
    """Verify a household's pickup OTP with expiry, lockout, attempt tracking, audit logging, and replay protection."""
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    did = auth.parse_entity_id(delivery_id_raw)
    deliv = d.deliveries.find_one({"_id": did, "supplier_id": sup["_id"]})
    if not deliv:
        raise HTTPException(404, "Delivery record not found")

    now = datetime.now(timezone.utc)
    pid = deliv["pool_id"]
    oid = deliv["order_line_id"]

    if deliv.get("delivery_status") == "DELIVERED" or deliv.get("otp_verified_at") is not None:
        ledger.append(
            d,
            "otp_pickup_replay_blocked",
            {
                "pool": str(pid),
                "delivery_id": str(did),
                "order_id": str(oid),
                "supplier_id": str(sup["_id"]),
                "actor_user_id": str(user["_id"]),
            },
            related_pool_id=pid,
            related_order_id=oid,
        )
        raise HTTPException(409, "OTP already verified and goods already collected for this household")

    locked_until = deliv.get("otp_locked_until")
    if isinstance(locked_until, datetime) and now < _as_utc(locked_until):
        ledger.append(
            d,
            "otp_pickup_locked",
            {
                "pool": str(pid),
                "delivery_id": str(did),
                "order_id": str(oid),
                "supplier_id": str(sup["_id"]),
                "actor_user_id": str(user["_id"]),
                "locked_until": _as_utc(locked_until).isoformat(),
            },
            related_pool_id=pid,
            related_order_id=oid,
        )
        raise HTTPException(429, "Too many failed OTP attempts. Delivery verification is temporarily locked. Try again later.")

    expires_at = deliv.get("otp_expires_at")
    if expires_at is None and isinstance(deliv.get("created_at"), datetime):
        expires_at = _as_utc(deliv["created_at"]) + timedelta(hours=DELIVERY_OTP_EXPIRY_HOURS)
    if isinstance(expires_at, datetime) and now > _as_utc(expires_at):
        ledger.append(
            d,
            "otp_pickup_expired",
            {
                "pool": str(pid),
                "delivery_id": str(did),
                "order_id": str(oid),
                "supplier_id": str(sup["_id"]),
                "actor_user_id": str(user["_id"]),
                "expired_at": _as_utc(expires_at).isoformat(),
            },
            related_pool_id=pid,
            related_order_id=oid,
        )
        raise HTTPException(410, "Pickup OTP has expired")

    if not deliv.get("pickup_otp_hash") or not verify_pickup_otp(otp, deliv["pickup_otp_hash"]):
        updated_attempt = d.deliveries.find_one_and_update(
            {"_id": did},
            {
                "$inc": {"otp_attempts": 1},
                "$set": {"otp_last_attempt_at": now, "updated_at": now},
            },
            return_document=ReturnDocument.AFTER,
        )
        attempts = int((updated_attempt or {}).get("otp_attempts", 1))
        locked = attempts >= DELIVERY_OTP_MAX_ATTEMPTS
        if locked:
            lock_until = now + timedelta(seconds=DELIVERY_OTP_LOCKOUT_SECONDS)
            d.deliveries.update_one(
                {"_id": did},
                {"$set": {"otp_locked_until": lock_until, "updated_at": now}},
            )
        ledger.append(
            d,
            "otp_pickup_failed",
            {
                "pool": str(pid),
                "delivery_id": str(did),
                "order_id": str(oid),
                "supplier_id": str(sup["_id"]),
                "actor_user_id": str(user["_id"]),
                "attempt": attempts,
                "max_attempts": DELIVERY_OTP_MAX_ATTEMPTS,
                "locked": locked,
            },
            related_pool_id=pid,
            related_order_id=oid,
        )
        if locked:
            raise HTTPException(
                429,
                "Maximum OTP attempts exceeded. Delivery verification is temporarily locked for 15 minutes.",
            )
        remaining = max(0, DELIVERY_OTP_MAX_ATTEMPTS - attempts)
        raise HTTPException(400, f"Invalid pickup OTP ({remaining} attempts remaining)")

    def _txn(session: Optional[ClientSession]) -> dict[str, Any]:
        updated = d.deliveries.find_one_and_update(
            {"_id": did, "delivery_status": {"$ne": "DELIVERED"}, "otp_verified_at": None},
            {
                "$set": {
                    "delivery_status": "DELIVERED",
                    "delivered_at": now,
                    "otp_verified_at": now,
                    "otp_verified_by": user["_id"],
                    "otp_locked_until": None,
                    "pickup_otp_demo": None,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
            session=session,
        )
        if not updated:
            raise HTTPException(409, "Duplicate pickup prevented")

        order = d.orders.find_one({"_id": oid}, session=session)
        captured_rupees = 0.0
        released_rupees = 0.0
        if order and order.get("wallet_reserved"):
            reserved_p = int(order.get("reserved_paise") or rupees_to_paise(order.get("hold", 0)))
            capture_p = int(
                order.get("final_amount_paise")
                or rupees_to_paise(order.get("final_amount") or order.get("charged") or order.get("hold", 0))
            )
            if capture_p > reserved_p:
                capture_p = reserved_p
            w_res = wallet_svc.capture_and_release_for_order(
                d,
                household_id=order["household_id"],
                user_id=order.get("user_id"),
                order_id=oid,
                pool_id=pid,
                reserved_paise=reserved_p,
                capture_paise=capture_p,
                idempotency_prefix=f"otp-delivery-{did}",
                description=f"Captured payment on OTP delivery for Pool #{pid}",
                session=session,
            )
            captured_rupees = paise_to_rupees(w_res["captured_paise"])
            released_rupees = paise_to_rupees(w_res["released_paise"])
            d.orders.update_one(
                {"_id": oid},
                {
                    "$set": {
                        "status": "completed",
                        "charged": captured_rupees,
                        "refunded": released_rupees,
                        "delivered_at": now,
                        "updated_at": now,
                    }
                },
                session=session,
            )
            d.payments.update_one(
                {"order_line_id": oid},
                {
                    "$set": {
                        "charged_amount": captured_rupees,
                        "refunded_amount": released_rupees,
                        "status": "charged",
                        "updated_at": now,
                    }
                },
                session=session,
            )
        elif order:
            charged_val = float(order.get("final_amount") or order.get("charged") or order.get("hold", 0))
            refunded_val = max(0.0, round(float(order.get("hold", 0)) - charged_val, 2))
            d.orders.update_one(
                {"_id": oid, "status": {"$in": ["held", "confirmed", "in_delivery", "charged"]}},
                {"$set": {"status": "completed", "charged": charged_val, "refunded": refunded_val, "delivered_at": now, "updated_at": now}},
                session=session,
            )
            d.payments.update_one(
                {"order_line_id": oid},
                {"$set": {"charged_amount": charged_val, "refunded_amount": refunded_val, "status": "charged", "updated_at": now}},
                session=session,
            )
            captured_rupees = charged_val
            released_rupees = refunded_val

        return {"captured": captured_rupees, "released": released_rupees}

    cap_out = db.run_in_transaction(_txn)

    ledger.append(
        d,
        "otp_pickup_verified",
        {
            "pool": pid,
            "delivery_id": str(did),
            "order_id": str(oid),
            "supplier_id": sup["_id"],
            "qty": deliv.get("qty"),
            "captured": cap_out["captured"],
            "released": cap_out["released"],
        },
        related_pool_id=pid,
        related_order_id=oid,
    )

    # Check if all deliveries for this pool are now DELIVERED
    all_delivs = list(d.deliveries.find({"pool_id": pid, "supplier_id": sup["_id"]}))
    delivered_count = sum(1 for x in all_delivs if x.get("delivery_status") == "DELIVERED")
    all_done = len(all_delivs) > 0 and delivered_count == len(all_delivs)

    released_70 = 0.0
    if all_done:
        d.pools.update_one(
            {"_id": pid, "created_by_supplier": True},
            {"$set": {"state": "COMPLETED", "delivery_stage": "COMPLETED", "updated_at": now}},
        )
        aid = deliv.get("award_id")
        assignment = d.supplier_assignments.find_one({"_id": aid}) if aid is not None else d.supplier_assignments.find_one({"pool_id": pid, "supplier_id": sup["_id"], "status": {"$in": ["ACCEPTED", "IN_DELIVERY"]}})
        if assignment and assignment.get("settlement_status") == "PENDING":
            total_val = float(assignment["total_amount"])
            released_70 = round(total_val * 0.70, 2)
            pending_30 = round(total_val - released_70, 2)
            d.supplier_assignments.update_one(
                {"_id": assignment["_id"]},
                {"$set": {
                    "status": "COMPLETED",
                    "settlement_status": "PARTIAL_70",
                    "released_amount": released_70,
                    "pending_amount": pending_30,
                    "updated_at": now,
                }},
            )
            if assignment.get("supplier_product_id"):
                d.supplier_products.update_one(
                    {"_id": assignment["supplier_product_id"]},
                    {"$inc": {"reserved_stock": -float(assignment["total_qty"])}},
                )
            d.suppliers.update_one({"_id": sup["_id"]}, {"$inc": {"completed_orders": 1}})
            ledger.append(
                d,
                "payment_released_70",
                {"pool": pid, "assignment_id": str(assignment["_id"]), "supplier_id": sup["_id"], "released_amount": released_70, "pending_amount": pending_30},
                related_pool_id=pid,
            )

    return {
        "ok": True,
        "delivery_id": str(did),
        "delivery_status": "DELIVERED",
        "captured_amount": cap_out["captured"],
        "released_amount": cap_out["released"],
        "pool_progress": {"delivered": delivered_count, "total": len(all_delivs), "all_delivered": all_done},
        "released_70_amount": released_70,
    }


def release_final_settlement(d: Database, user: dict[str, Any], assignment_id_raw: str) -> dict[str, Any]:
    """Release remaining 30% after 48-hour complaint-free window and mark pool & payments SETTLED/RELEASED."""
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    aid = auth.parse_entity_id(assignment_id_raw)
    assignment = d.supplier_assignments.find_one({"_id": aid, "supplier_id": sup["_id"]})
    if not assignment:
        raise HTTPException(404, "Assignment not found")
    if assignment.get("settlement_status") == "RELEASED_100":
        return {"ok": True, "already_released": True, "settlement_status": "RELEASED_100"}
    if assignment.get("settlement_status") != "PARTIAL_70":
        raise HTTPException(409, "All household deliveries must be OTP-verified before final settlement release")

    pid = assignment["pool_id"]
    open_delivery_complaint = d.deliveries.find_one(
        {"pool_id": pid, "complaint_status": {"$in": ["OPEN", "ESCALATED", "PENDING"]}}
    )
    if open_delivery_complaint:
        raise HTTPException(409, "Cannot release final 30% while a delivery complaint is open")

    open_complaint_doc = d.complaints.find_one(
        {"pool_id": pid, "status": {"$in": ["OPEN", "IN_REVIEW", "ESCALATED", "PENDING"]}}
    )
    if open_complaint_doc:
        raise HTTPException(409, "Cannot release final 30% while a complaint record is open")

    delivs = list(d.deliveries.find({"pool_id": pid, "supplier_id": sup["_id"]}))
    if not delivs or any(x.get("delivery_status") != "DELIVERED" for x in delivs):
        raise HTTPException(409, "All household deliveries must be completed before final settlement release")

    delivered_times = [_as_utc(x["delivered_at"]) for x in delivs if isinstance(x.get("delivered_at"), datetime)]
    completed_at = max(delivered_times) if delivered_times else (
        _as_utc(assignment["updated_at"]) if isinstance(assignment.get("updated_at"), datetime) else None
    )
    now = datetime.now(timezone.utc)
    if completed_at is not None:
        window_ends_at = completed_at + timedelta(hours=SETTLEMENT_COMPLAINT_WINDOW_HOURS)
        if now < window_ends_at:
            remaining_hours = round((window_ends_at - now).total_seconds() / 3600, 1)
            raise HTTPException(
                409,
                f"Cannot release final 30% during the 48-hour complaint window ({remaining_hours}h remaining; eligible after {window_ends_at.isoformat()})",
            )

    final_30 = float(assignment.get("pending_amount", 0.0))
    total_val = float(assignment["total_amount"])
    updated_assignment = d.supplier_assignments.find_one_and_update(
        {"_id": aid, "settlement_status": "PARTIAL_70"},
        {
            "$set": {
                "settlement_status": "RELEASED_100",
                "released_amount": total_val,
                "pending_amount": 0.0,
                "final_released_at": now,
                "updated_at": now,
            }
        },
        return_document=ReturnDocument.AFTER,
    )
    if not updated_assignment:
        return {"ok": True, "already_released": True, "settlement_status": "RELEASED_100"}

    d.payments.update_many(
        {"pool_id": pid, "status": "charged"},
        {"$set": {"status": "released", "updated_at": now}},
    )
    d.pools.update_one({"_id": pid}, {"$set": {"state": "settled", "updated_at": now}})
    ledger.append(
        d,
        "payment_released_30",
        {"pool": str(pid), "assignment_id": str(aid), "supplier_id": str(sup["_id"]), "released_amount": final_30, "total_released": total_val},
        related_pool_id=pid,
    )
    return {"ok": True, "settlement_status": "RELEASED_100", "released_30_amount": final_30, "total_released": total_val}
