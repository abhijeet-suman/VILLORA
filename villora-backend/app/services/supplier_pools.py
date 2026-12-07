"""Supplier-controlled pool creation, lifecycle transitions, 3 supplier decisions, and delivery stages."""
from __future__ import annotations

import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from bson import ObjectId
from fastapi import HTTPException
from pymongo import ReturnDocument
from pymongo.client_session import ClientSession
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from .. import auth, db, ledger
from ..auction import next_tier, unit_price
from ..models import (
    DeliveryDoc,
    DeliveryStatus,
    PoolDoc,
    PoolExtensionEntry,
    PoolOfferingDoc,
    SupplierAssignmentDoc,
    SupplierAssignmentStatus,
    hash_pickup_otp,
    rupees_to_paise,
)
from . import wallet as wallet_svc
from .onboarding import _serialize
from .supplier import _ensure_master_product, _next_int_id, _normalize_unit, get_supplier_for_user, is_farmer_supplier, resolve_tier_for_qty

ACTIVE_SUPPLIER_POOL_STATES = ["open", "OPEN", "target_reached", "TARGET_REACHED", "extended", "EXTENDED", "awaiting_supplier", "AWAITING_SUPPLIER", "confirmed", "CONFIRMED", "in_delivery", "IN_DELIVERY"]
JOINABLE_POOL_STATES = ["open", "OPEN", "target_reached", "TARGET_REACHED", "extended", "EXTENDED"]
LIVE_ORDER_STATUSES = ["held", "confirmed", "in_delivery", "delivered", "completed", "charged"]


def _id_str(val: Any) -> Any:
    return str(val) if isinstance(val, ObjectId) else val


def _notify_users(
    d: Database,
    user_ids: list[Any],
    *,
    title: str,
    message: str,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    if not user_ids:
        return
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=14)
    seen = set()
    docs = []
    for uid in user_ids:
        if uid is None:
            continue
        key = str(uid)
        if key in seen:
            continue
        seen.add(key)
        doc: dict[str, Any] = {
            "user_id": uid,
            "channel": "in_app",
            "title": title[:160],
            "message": message[:1000],
            "is_read": False,
            "created_at": now,
            "expires_at": expires,
        }
        if metadata:
            doc["metadata"] = metadata
        docs.append(doc)
    if docs:
        d.notifications.insert_many(docs)


def _pool_household_user_ids(d: Database, pool_id: Any) -> list[Any]:
    orders = list(d.orders.find({"pool_id": pool_id, "status": {"$in": LIVE_ORDER_STATUSES}}, {"user_id": 1, "family_id": 1}))
    uids = [o["user_id"] for o in orders if o.get("user_id") is not None]
    fids = [o["family_id"] for o in orders if o.get("family_id") is not None]
    if fids:
        for fam in d.families.find({"_id": {"$in": fids}}, {"primary_contact_user_id": 1, "member_user_ids": 1}):
            if fam.get("primary_contact_user_id") is not None:
                uids.append(fam["primary_contact_user_id"])
            for m in fam.get("member_user_ids") or []:
                uids.append(m)
    return uids


def _pool_basket_stats(d: Database, pool_id: Any) -> tuple[float, int, int]:
    r = next(d.orders.aggregate([
        {"$match": {"pool_id": pool_id, "status": {"$in": LIVE_ORDER_STATUSES}}},
        {"$group": {"_id": None, "total_qty": {"$sum": "$qty"}, "order_count": {"$sum": 1}, "hset": {"$addToSet": "$household_id"}}},
    ]), None)
    return (float(r["total_qty"]), len(r["hset"]), int(r["order_count"])) if r else (0.0, 0, 0)


def _convert_supplier_tiers(sp_tiers: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    sorted_t = sorted(sp_tiers, key=lambda t: float(t.get("min_qty", 1)))
    out: list[dict[str, Any]] = []
    highest_price = 0.0
    for idx, t in enumerate(sorted_t):
        p = float(t["price_per_unit"])
        highest_price = max(highest_price, p)
        from_q = 0 if idx == 0 else float(t["min_qty"])
        to_q = float(t["max_qty"]) if t.get("max_qty") is not None else None
        out.append({"from_qty": from_q, "to_qty": to_q, "price": p})
    return out, highest_price


def _resolve_target_area(
    d: Database,
    sup: dict[str, Any],
    sp: dict[str, Any],
    *,
    village_raw: Optional[str],
    cluster_id_raw: Any,
) -> dict[str, Any]:
    """Validate and resolve a single target village/cluster for supplier pool creation."""
    village_name = (village_raw or "").strip()
    cluster = None
    village_doc = None
    cid_input = cluster_id_raw

    if village_name:
        village_doc = d.villages.find_one({"name": {"$regex": f"^{re.escape(village_name)}$", "$options": "i"}})
        if village_doc:
            village_name = village_doc["name"]
            if cid_input is None:
                cid_input = village_doc.get("cluster_id")

    if cid_input is not None:
        cid = auth.parse_entity_id(str(cid_input))
        cluster = d.clusters.find_one({"_id": cid})
        if not cluster:
            raise HTTPException(404, "Target cluster not found")
        if not village_name:
            v_in_cluster = d.villages.find_one({"cluster_id": cid})
            if v_in_cluster:
                village_doc = v_in_cluster
                village_name = v_in_cluster["name"]
            else:
                village_name = cluster["name"]
    else:
        cid = None
        if not village_name:
            raise HTTPException(422, "Select a target village or cluster")

    sup_clusters = sup.get("serviceable_clusters") or []
    sp_clusters = sp.get("serviceable_clusters") or []
    allowed_clusters = sp_clusters if sp_clusters else sup_clusters
    if cid is not None and allowed_clusters and cid not in allowed_clusters:
        raise HTTPException(403, f"You are not authorized to create a pool for cluster '{cid}'")

    sp_villages = [v.lower() for v in (sp.get("serviceable_villages") or [])]
    sup_villages = [v.lower() for v in (sup.get("available_delivery_locations") or [])]
    allowed_villages = sp_villages or sup_villages
    if allowed_villages and village_name.lower() not in allowed_villages and (not cid or cid not in allowed_clusters):
        raise HTTPException(403, f"Delivery location '{village_name}' is outside your authorized coverage")

    return {
        "village_name": village_name,
        "village_doc": village_doc,
        "cluster_id": cid,
        "allowed_clusters": allowed_clusters,
    }


def create_supplier_pool_offering(
    d: Database,
    user: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Create a common parent offering and one independent area pool instance per selected village."""
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers sell directly without supplier pools.")
    if sup.get("verification_status") != "VERIFIED" and sup.get("is_verified") is not True:
        raise HTTPException(403, "Only verified suppliers can create pools")

    sp_id = auth.parse_entity_id(str(payload["supplier_product_id"]))
    sp = d.supplier_products.find_one({"_id": sp_id, "supplier_id": sup["_id"]})
    if not sp:
        raise HTTPException(404, "Catalogue product not found for your supplier account")
    if sp.get("is_active") is False:
        raise HTTPException(409, "Cannot create a pool for an inactive product")

    min_qty = float(payload["minimum_quantity"])
    max_qty = float(payload["maximum_quantity"])
    if min_qty <= 0 or max_qty < min_qty:
        raise HTTPException(422, "maximum_quantity must be >= minimum_quantity and > 0")

    avail_stock = float(sp.get("available_stock", 0))
    if avail_stock < min_qty:
        raise HTTPException(422, f"Available stock ({avail_stock}) is below minimum required quantity ({min_qty})")

    unit = _normalize_unit(payload.get("quantity_unit") or sp.get("unit") or "unit")
    sp_unit = _normalize_unit(sp.get("unit") or unit)
    if unit != sp_unit:
        raise HTTPException(422, f"Pool unit '{unit}' must match catalogue product unit '{sp_unit}'")

    # Normalize target villages (supports multi-village list or legacy single village/cluster_id)
    raw_villages = payload.get("villages") or []
    target_inputs: list[tuple[Optional[str], Any]] = []
    seen_v: set[str] = set()
    for v_item in raw_villages:
        cleaned = str(v_item or "").strip()
        if cleaned and cleaned.lower() not in seen_v:
            seen_v.add(cleaned.lower())
            target_inputs.append((cleaned, payload.get("cluster_id")))

    if not target_inputs:
        single_v = (payload.get("village") or "").strip()
        target_inputs.append((single_v or None, payload.get("cluster_id")))

    resolved_areas = [
        _resolve_target_area(d, sup, sp, village_raw=v_raw, cluster_id_raw=c_raw)
        for v_raw, c_raw in target_inputs
    ]
    # Deduplicate resolved village names in case aliases resolved to the same village
    dedup_areas: list[dict[str, Any]] = []
    seen_resolved: set[str] = set()
    for area in resolved_areas:
        key = area["village_name"].lower()
        if key not in seen_resolved:
            seen_resolved.add(key)
            dedup_areas.append(area)
    resolved_areas = dedup_areas

    brand = (payload.get("brand") or sp.get("brand") or "Standard").strip()

    # Ensure master product link exists
    master_pid = sp.get("product_id")
    if master_pid is None:
        tiers_preview, max_p = _convert_supplier_tiers(sp.get("pricing_tiers") or [])
        master_pid = _ensure_master_product(
            d,
            name=sp["name"],
            category=sp.get("category", "Daily essentials"),
            brand=brand,
            unit=unit,
            shop_price=max_p or 100.0,
            description=sp.get("description"),
            images=sp.get("images") or [],
            serviceable_clusters=resolved_areas[0]["allowed_clusters"],
        )
        d.supplier_products.update_one({"_id": sp["_id"]}, {"$set": {"product_id": master_pid}})

    now = datetime.now(timezone.utc)

    # Check for any active pool for (product_id, brand, village) across all target areas before creating
    for area in resolved_areas:
        v_name = area["village_name"]
        dup_query: dict[str, Any] = {
            "product_id": master_pid,
            "brand": brand,
            "village": {"$regex": f"^{re.escape(v_name)}$", "$options": "i"},
            "state": {"$in": ACTIVE_SUPPLIER_POOL_STATES},
        }
        existing_pool = d.pools.find_one(dup_query)
        if existing_pool:
            is_legacy_orphan = (
                existing_pool.get("supplier_id") is None
                and not existing_pool.get("created_by_supplier")
            )
            if is_legacy_orphan and d.orders.count_documents({"pool_id": existing_pool["_id"]}) == 0:
                d.pools.update_one(
                    {"_id": existing_pool["_id"]},
                    {"$set": {"state": "cancelled", "updated_at": now}},
                )
            else:
                raise HTTPException(409, f"An active pool already exists for this product, brand, and village ({v_name})")

    opens_at = payload.get("opens_at") or now
    if isinstance(opens_at, str):
        opens_at = datetime.fromisoformat(opens_at.replace("Z", "+00:00"))
    if opens_at.tzinfo is None:
        opens_at = opens_at.replace(tzinfo=timezone.utc)

    duration_days = int(payload.get("collection_duration_days") or 3)
    if payload.get("closes_at"):
        closes_at = payload["closes_at"]
        if isinstance(closes_at, str):
            closes_at = datetime.fromisoformat(closes_at.replace("Z", "+00:00"))
        if closes_at.tzinfo is None:
            closes_at = closes_at.replace(tzinfo=timezone.utc)
    else:
        closes_at = opens_at + timedelta(days=duration_days)

    if closes_at <= opens_at:
        raise HTTPException(422, "Collection deadline must be after opening date")

    addl_days = int(payload.get("additional_collection_days") or 0)
    max_ext_count = int(payload.get("max_extension_count") if payload.get("max_extension_count") is not None else 2)
    max_ext_days = max(addl_days, 7)
    max_ext_deadline = closes_at + timedelta(days=max_ext_days)
    exp_deliv_hours = int(payload.get("expected_delivery_hours") or 24)
    instructions = (payload.get("instructions") or "").strip() or None

    payload_tiers = payload.get("pricing_tiers") or []
    sp_tiers = sp.get("pricing_tiers") or []
    if payload_tiers:
        tiers, max_tier_price = _convert_supplier_tiers(payload_tiers)
    elif len(sp_tiers) > 1:
        tiers, max_tier_price = _convert_supplier_tiers(sp_tiers)
    else:
        from . import ml_forecast
        master_doc = d.products.find_one({"_id": master_pid}) if master_pid is not None else None
        master_pg = str(master_doc.get("product_group") or "") if master_doc else ""
        base_p = payload.get("base_price")
        if base_p is None and sp_tiers:
            base_p = float(sp_tiers[0].get("price_per_unit") or 0) or None
        ml_tiers = ml_forecast.resolve_dynamic_tiers_for_product(
            name=sp.get("name", ""),
            category=sp.get("category", ""),
            product_group=master_pg,
            base_price=float(base_p) if base_p is not None else None,
        )
        if ml_tiers:
            tiers = ml_tiers
            max_tier_price = max(float(t["price"]) for t in tiers)
        elif sp_tiers:
            tiers, max_tier_price = _convert_supplier_tiers(sp_tiers)
        elif base_p is not None and float(base_p) > 0:
            max_tier_price = float(base_p)
            tiers = [{"from_qty": 0, "to_qty": None, "price": max_tier_price}]
        else:
            tiers, max_tier_price = [], 0.0

    if not tiers or max_tier_price <= 0:
        raise HTTPException(422, "Supplier product must have valid pricing tiers or base_price")

    # Create common parent offering (also acts as aggregation_group_id for future cross-village demand aggregation)
    offering_id = _next_int_id(d, "pool_offerings")
    target_village_names = [a["village_name"] for a in resolved_areas]
    offering_model = PoolOfferingDoc(
        _id=offering_id,
        supplier_id=sup["_id"],
        supplier_product_id=sp["_id"],
        product_id=master_pid,
        product_name=sp.get("name") or "Product",
        brand=brand,
        quantity_unit=unit,
        shop_price=max_tier_price,
        tiers=tiers,
        minimum_demand=min_qty,
        maximum_demand=max_qty,
        collection_duration_days=duration_days,
        additional_collection_days=addl_days,
        max_extension_count=max_ext_count,
        expected_delivery_hours=exp_deliv_hours,
        instructions=instructions,
        target_villages=target_village_names,
        area_pool_ids=[],
        aggregation_group_id=offering_id,
        status="ACTIVE",
        created_at=now,
        updated_at=now,
    )
    offering_doc = offering_model.to_mongo()
    d.pool_offerings.insert_one(offering_doc)

    created_views: list[dict[str, Any]] = []
    created_pool_ids: list[Any] = []
    for area in resolved_areas:
        v_name = area["village_name"]
        v_doc = area["village_doc"]
        cid = area["cluster_id"]
        new_pid = _next_int_id(d, "pools")
        pool_model = PoolDoc(
            _id=new_pid,
            product_id=master_pid,
            supplier_id=sup["_id"],
            supplier_product_id=sp["_id"],
            created_by_supplier=True,
            brand=brand,
            cluster_id=cid,
            village_id=v_doc["_id"] if v_doc else None,
            village=v_name,
            quantity_unit=unit,
            state="OPEN",
            opens_at=opens_at,
            closes_at=closes_at,
            collection_duration_days=duration_days,
            additional_collection_days=addl_days,
            additional_collection_applied=False,
            max_extension_count=max_ext_count,
            extension_count=0,
            max_extension_deadline=max_ext_deadline,
            expected_delivery_hours=exp_deliv_hours,
            instructions=instructions,
            shop_price=max_tier_price,
            tiers=tiers,
            minimum_demand=min_qty,
            maximum_demand=max_qty,
            awarded_supplier_id=sup["_id"],
            parent_offering_id=offering_id,
            aggregation_group_id=offering_id,
            is_area_instance=True,
            created_at=now,
            updated_at=now,
        )
        doc = pool_model.to_mongo()
        try:
            d.pools.insert_one(doc)
        except DuplicateKeyError:
            raise HTTPException(409, f"An active pool already exists for this product, brand, and village ({v_name})")
        created_pool_ids.append(new_pid)
        ledger.append(
            d,
            "supplier_pool_created",
            {
                "pool_id": new_pid,
                "parent_offering_id": offering_id,
                "supplier_id": _id_str(sup["_id"]),
                "product_id": _id_str(master_pid),
                "brand": brand,
                "village": v_name,
                "moq": min_qty,
                "max_qty": max_qty,
            },
            related_pool_id=new_pid,
        )
        created_views.append(build_supplier_pool_view(d, d.pools.find_one({"_id": new_pid}) or doc))

    d.pool_offerings.update_one(
        {"_id": offering_id},
        {"$set": {"area_pool_ids": created_pool_ids, "updated_at": now}},
    )
    offering_out = _serialize(d.pool_offerings.find_one({"_id": offering_id}) or offering_doc)
    return {"parent_offering": offering_out, "pools": created_views}


def create_supplier_pool(
    d: Database,
    user: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Create a supplier-controlled pool from an existing verified supplier product."""
    res = create_supplier_pool_offering(d, user, payload)
    return res["pools"][0]


def build_supplier_pool_view(d: Database, p: dict[str, Any], *, include_orders: bool = False) -> dict[str, Any]:
    pid = p["_id"]
    total_qty, hh_count, order_count = _pool_basket_stats(d, pid)
    prod = d.products.find_one({"_id": p.get("product_id")}) or {}
    tiers = p.get("tiers") or []
    cur_price = unit_price(tiers, total_qty) if tiers else float(p.get("shop_price", 0))
    nq, npz = next_tier(tiers, total_qty)
    moq = float(p.get("minimum_demand", 0))
    max_q = p.get("maximum_demand")
    state_upper = str(p.get("state", "OPEN")).upper()
    total_order_value = round(total_qty * (cur_price or float(p.get("shop_price", 0))), 2)

    out: dict[str, Any] = {
        "id": _id_str(pid),
        "supplier_id": _id_str(p.get("supplier_id")),
        "supplier_product_id": _id_str(p.get("supplier_product_id")),
        "product_id": _id_str(p.get("product_id")),
        "product": prod.get("name_en") or prod.get("name") or "Product",
        "brand": p.get("brand") or prod.get("brand") or "Standard",
        "unit": p.get("quantity_unit") or prod.get("unit") or "unit",
        "village": p.get("village"),
        "cluster_id": _id_str(p.get("cluster_id")),
        "state": state_upper,
        "delivery_stage": p.get("delivery_stage"),
        "minimum_quantity": moq,
        "maximum_quantity": max_q,
        "total_qty": total_qty,
        "households": hh_count,
        "order_count": order_count,
        "progress_pct": round(min(100.0, (total_qty / moq) * 100), 1) if moq > 0 else 100.0,
        "moq_reached": total_qty >= moq if moq > 0 else True,
        "shop_price": float(p.get("shop_price", 0)),
        "current_unit_price": cur_price,
        "total_order_value": total_order_value,
        "next_tier_qty": nq,
        "next_tier_price": npz,
        "tiers": tiers,
        "opens_at": p.get("opens_at"),
        "closes_at": p.get("closes_at"),
        "target_reached_at": p.get("target_reached_at"),
        "additional_collection_days": p.get("additional_collection_days", 0),
        "extension_count": p.get("extension_count", 0),
        "max_extension_count": p.get("max_extension_count", 2),
        "max_extension_deadline": p.get("max_extension_deadline"),
        "expected_delivery_hours": p.get("expected_delivery_hours", 24),
        "expected_delivery_at": p.get("expected_delivery_at"),
        "decision_deadline": p.get("decision_deadline"),
        "supplier_decision": p.get("supplier_decision"),
        "supplier_decision_at": p.get("supplier_decision_at"),
        "cancellation_reason": p.get("cancellation_reason"),
        "instructions": p.get("instructions"),
        "extensions": p.get("extensions") or [],
        "parent_offering_id": _id_str(p.get("parent_offering_id")),
        "aggregation_group_id": _id_str(p.get("aggregation_group_id")),
        "is_area_instance": bool(p.get("is_area_instance", False)),
        "created_at": p.get("created_at"),
    }

    if include_orders:
        orders = list(d.orders.find({"pool_id": pid, "status": {"$in": LIVE_ORDER_STATUSES}}).sort("created_at", 1))
        fam_ids = [o["family_id"] for o in orders if o.get("family_id") is not None]
        hh_ids = [o["household_id"] for o in orders if o.get("household_id") is not None]
        fams = {f["_id"]: f for f in d.families.find({"_id": {"$in": fam_ids}}, {"family_name": 1})} if fam_ids else {}
        hhs = {h["_id"]: h for h in d.households.find({"_id": {"$in": hh_ids}}, {"name": 1, "village": 1})} if hh_ids else {}
        delivs = {dv["order_line_id"]: dv for dv in d.deliveries.find({"pool_id": pid})}
        order_rows = []
        for o in orders:
            fam = fams.get(o.get("family_id")) or {}
            hh = hhs.get(o.get("household_id")) or {}
            dv = delivs.get(o["_id"])
            order_rows.append({
                "order_id": _id_str(o["_id"]),
                "household_id": _id_str(o.get("household_id")),
                "household_name": fam.get("family_name") or hh.get("name") or f"Household #{o.get('household_id')}",
                "qty": float(o["qty"]),
                "unit": o.get("unit") or out["unit"],
                "reserved_amount": float(o.get("hold", 0)),
                "final_amount": float(o.get("final_amount") or o.get("charged") or round(float(o["qty"]) * (cur_price or float(p["shop_price"])), 2)),
                "status": o.get("status"),
                "delivery_id": _id_str(dv["_id"]) if dv else None,
                "delivery_status": dv.get("delivery_status") if dv else None,
                "otp_verified_at": dv.get("otp_verified_at") if dv else None,
            })
        out["orders"] = order_rows
    return out


def list_supplier_pools(d: Database, user: dict[str, Any], *, state_filter: Optional[str] = None) -> list[dict[str, Any]]:
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers sell directly without supplier pools.")
    query: dict[str, Any] = {"supplier_id": sup["_id"]}
    if state_filter and state_filter.upper() != "ALL":
        sf = state_filter.upper()
        query["state"] = {"$in": [sf, sf.lower()]}
    rows = list(d.pools.find(query).sort("created_at", -1))
    return [build_supplier_pool_view(d, p, include_orders=True) for p in rows]


def group_pools_by_offering(d: Database, pools_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group area pool instances by their parent offering for area-wise supplier dashboard view."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for p in pools_list:
        oid = p.get("parent_offering_id")
        if oid is None:
            continue
        grouped.setdefault(str(oid), []).append(p)

    if not grouped:
        return []

    offering_ids = []
    for k in grouped:
        try:
            offering_ids.append(auth.parse_entity_id(k))
        except HTTPException:
            offering_ids.append(k)
    offering_docs = {str(o["_id"]): o for o in d.pool_offerings.find({"_id": {"$in": offering_ids}})}

    out: list[dict[str, Any]] = []
    for oid_str, area_pools in grouped.items():
        off = offering_docs.get(oid_str) or {}
        first = area_pools[0]
        combined_qty = round(sum(float(a.get("total_qty", 0)) for a in area_pools), 2)
        combined_hh = sum(int(a.get("households", 0)) for a in area_pools)
        combined_orders = sum(int(a.get("order_count", 0)) for a in area_pools)
        moq_reached_count = sum(1 for a in area_pools if a.get("moq_reached"))
        out.append({
            "parent_offering_id": oid_str,
            "aggregation_group_id": _id_str(off.get("aggregation_group_id")) or first.get("aggregation_group_id") or oid_str,
            "product": off.get("product_name") or first.get("product"),
            "brand": off.get("brand") or first.get("brand"),
            "unit": off.get("quantity_unit") or first.get("unit"),
            "shop_price": off.get("shop_price") or first.get("shop_price"),
            "minimum_quantity": off.get("minimum_demand") or first.get("minimum_quantity"),
            "maximum_quantity": off.get("maximum_demand") or first.get("maximum_quantity"),
            "target_villages": off.get("target_villages") or [a.get("village") for a in area_pools],
            "area_count": len(area_pools),
            "combined_qty": combined_qty,
            "combined_households": combined_hh,
            "combined_orders": combined_orders,
            "moq_reached_count": moq_reached_count,
            "created_at": off.get("created_at") or first.get("created_at"),
            "areas": [
                {
                    "pool_id": a["id"],
                    "village": a["village"],
                    "total_qty": a["total_qty"],
                    "minimum_quantity": a["minimum_quantity"],
                    "households": a["households"],
                    "order_count": a["order_count"],
                    "progress_pct": a["progress_pct"],
                    "moq_reached": a["moq_reached"],
                    "state": a["state"],
                    "delivery_stage": a.get("delivery_stage"),
                    "closes_at": a.get("closes_at"),
                    "current_unit_price": a.get("current_unit_price"),
                }
                for a in area_pools
            ],
        })
    return out


def evaluate_pool_target_reached(d: Database, pool_id: Any) -> Optional[dict[str, Any]]:
    """If an OPEN/EXTENDED pool reaches MOQ, mark it TARGET_REACHED without closing collection."""
    p = d.pools.find_one({"_id": pool_id})
    if not p:
        return None
    state_up = str(p.get("state", "")).upper()
    moq = float(p.get("minimum_demand", 0))
    if moq <= 0 or state_up not in ("OPEN", "EXTENDED"):
        return p

    total_qty, hh_count, _ = _pool_basket_stats(d, pool_id)
    if total_qty < moq:
        return p

    now = datetime.now(timezone.utc)
    updated = d.pools.find_one_and_update(
        {"_id": pool_id, "state": {"$in": ["open", "OPEN", "extended", "EXTENDED"]}},
        {"$set": {"state": "TARGET_REACHED", "target_reached_at": p.get("target_reached_at") or now, "updated_at": now}},
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        return d.pools.find_one({"_id": pool_id})

    ledger.append(
        d,
        "pool_target_reached",
        {"pool_id": _id_str(pool_id), "total_qty": total_qty, "moq": moq, "households": hh_count},
        related_pool_id=pool_id,
    )
    # Notify supplier & participating villagers
    notify_uids = _pool_household_user_ids(d, pool_id)
    if updated.get("supplier_id") is not None:
        sup = d.suppliers.find_one({"_id": updated["supplier_id"]}, {"user_id": 1})
        if sup and sup.get("user_id") is not None:
            notify_uids.append(sup["user_id"])
    _notify_users(
        d,
        notify_uids,
        title="Pool Target Reached (MOQ Met)!",
        message=f"Pool #{pool_id} ({updated.get('village')}) reached {total_qty} units (MOQ {moq}). Orders remain open until cutoff.",
        metadata={"pool_id": _id_str(pool_id), "state": "TARGET_REACHED"},
    )
    return updated


def confirm_pool_fulfilment(
    d: Database,
    user: dict[str, Any],
    pool_id_raw: str,
    *,
    expected_delivery_at: Optional[datetime] = None,
) -> dict[str, Any]:
    """Decision A: READY TO FULFIL — lock pool, freeze order snapshots, create OTP deliveries, notify households."""
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers sell directly without supplier pools.")
    pid = auth.parse_entity_id(pool_id_raw)
    pool = d.pools.find_one({"_id": pid, "supplier_id": sup["_id"]})
    if not pool:
        raise HTTPException(404, "Pool not found for your supplier account")

    state_up = str(pool.get("state", "")).upper()
    if state_up in ("CONFIRMED", "IN_DELIVERY", "COMPLETED", "SETTLED"):
        raise HTTPException(409, f"Pool is already {state_up}")
    if state_up in ("CANCELLED", "FAILED"):
        raise HTTPException(409, f"Cannot confirm a {state_up} pool")

    orders = list(d.orders.find({"pool_id": pid, "status": {"$in": ["held", "confirmed"]}}))
    if not orders:
        raise HTTPException(409, "Cannot confirm a pool with zero active household orders")

    total_qty = sum(float(o["qty"]) for o in orders)
    tiers = pool.get("tiers") or []
    final_unit_price = float(unit_price(tiers, total_qty) or pool["shop_price"])
    prod = d.products.find_one({"_id": pool["product_id"]}) or {}
    unit = pool.get("quantity_unit") or prod.get("unit") or "unit"
    now = datetime.now(timezone.utc)
    deliv_eta = expected_delivery_at or (now + timedelta(hours=int(pool.get("expected_delivery_hours") or 24)))

    def _txn(session: Optional[ClientSession]) -> dict[str, Any]:
        # Reserve stock on supplier product if linked
        sp_id = pool.get("supplier_product_id")
        if sp_id is not None:
            upd_sp = d.supplier_products.find_one_and_update(
                {"_id": sp_id, "supplier_id": sup["_id"], "available_stock": {"$gte": total_qty}},
                {"$inc": {"available_stock": -total_qty, "reserved_stock": total_qty}, "$set": {"updated_at": now}},
                return_document=ReturnDocument.AFTER,
                session=session,
            )
            if not upd_sp:
                raise HTTPException(409, f"Insufficient available stock to fulfil {total_qty} {unit}")

        # Freeze pool
        locked = d.pools.find_one_and_update(
            {"_id": pid, "supplier_id": sup["_id"], "state": {"$nin": ["CONFIRMED", "confirmed", "IN_DELIVERY", "in_delivery", "COMPLETED", "completed", "CANCELLED", "cancelled", "FAILED", "failed"]}},
            {
                "$set": {
                    "state": "CONFIRMED",
                    "delivery_stage": "CONFIRMED",
                    "supplier_decision": "READY_TO_FULFIL",
                    "supplier_decision_at": now,
                    "expected_delivery_at": deliv_eta,
                    "final_unit_price": final_unit_price,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
            session=session,
        )
        if not locked:
            raise HTTPException(409, "Pool state changed concurrently; please refresh")

        aid = _next_int_id(d, "supplier_assignments")
        total_amount = round(total_qty * final_unit_price, 2)
        assignment = SupplierAssignmentDoc(
            _id=aid,
            pool_id=pid,
            supplier_id=sup["_id"],
            supplier_product_id=sp_id or 0,
            product_id=pool["product_id"],
            product_name=prod.get("name_en") or prod.get("name") or "Product",
            brand=pool.get("brand") or "Standard",
            unit=unit,
            village=pool["village"],
            cluster_id=pool.get("cluster_id"),
            total_qty=total_qty,
            household_count=len({o["household_id"] for o in orders}),
            unit_price=final_unit_price,
            pricing_tier_snapshot={"price_per_unit": final_unit_price, "total_qty": total_qty},
            delivery_fee=0.0,
            effective_unit_price=final_unit_price,
            total_amount=total_amount,
            status=SupplierAssignmentStatus.ACCEPTED,
            delivery_deadline=deliv_eta,
            accepted_at=now,
            settlement_status="PENDING",
            released_amount=0.0,
            pending_amount=total_amount,
        ).to_mongo()
        d.supplier_assignments.insert_one(assignment, session=session)

        for o in orders:
            o_qty = float(o["qty"])
            final_amt = round(o_qty * final_unit_price, 2)
            # Ensure final payable never exceeds reserved hold
            hold_amt = float(o["hold"])
            if final_amt > hold_amt:
                final_amt = hold_amt
            d.orders.update_one(
                {"_id": o["_id"], "status": "held"},
                {
                    "$set": {
                        "status": "confirmed",
                        "unit_price_snapshot": final_unit_price,
                        "final_amount": final_amt,
                        "final_amount_paise": rupees_to_paise(final_amt),
                        "confirmed_at": now,
                        "updated_at": now,
                    }
                },
                session=session,
            )
            if not d.deliveries.find_one({"order_line_id": o["_id"]}, session=session):
                otp_plain = f"{secrets.randbelow(900000) + 100000}"
                deliv = DeliveryDoc(
                    pool_id=pid,
                    supplier_id=sup["_id"],
                    award_id=aid,
                    order_line_id=o["_id"],
                    delivery_status=DeliveryStatus.PENDING,
                    delivery_location=pool.get("village"),
                    expected_delivery_at=deliv_eta,
                    pickup_otp_hash=hash_pickup_otp(otp_plain),
                    otp_expires_at=now + timedelta(hours=72),
                ).to_mongo()
                deliv["household_id"] = o.get("household_id")
                deliv["family_id"] = o.get("family_id")
                deliv["qty"] = o_qty
                deliv["unit"] = unit
                deliv["pickup_otp_demo"] = otp_plain
                d.deliveries.insert_one(deliv, session=session)

        return {"pool": locked, "assignment_id": aid, "total_amount": total_amount}

    res = db.run_in_transaction(_txn)
    ledger.append(
        d,
        "supplier_pool_confirmed",
        {"pool_id": _id_str(pid), "supplier_id": _id_str(sup["_id"]), "total_qty": total_qty, "final_unit_price": final_unit_price, "total_amount": res["total_amount"]},
        related_pool_id=pid,
    )
    _notify_users(
        d,
        _pool_household_user_ids(d, pid),
        title="Supplier Confirmed Your Pool!",
        message=f"Pool #{pid} ({pool.get('village')}) is confirmed at ₹{final_unit_price}/{unit}. Expected delivery by {deliv_eta.strftime('%d %b %I:%M %p')}.",
        metadata={"pool_id": _id_str(pid), "state": "CONFIRMED"},
    )
    return {"ok": True, "pool": build_supplier_pool_view(d, res["pool"], include_orders=True)}


def extend_pool_collection(
    d: Database,
    user: dict[str, Any],
    pool_id_raw: str,
    *,
    reason: str,
    additional_days: Optional[int] = None,
    new_deadline: Optional[datetime] = None,
) -> dict[str, Any]:
    """Decision B: EXTEND COLLECTION — extend deadline within configured limits, reopen collection."""
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers sell directly without supplier pools.")
    pid = auth.parse_entity_id(pool_id_raw)
    pool = d.pools.find_one({"_id": pid, "supplier_id": sup["_id"]})
    if not pool:
        raise HTTPException(404, "Pool not found for your supplier account")

    state_up = str(pool.get("state", "")).upper()
    if state_up not in ("OPEN", "TARGET_REACHED", "EXTENDED", "AWAITING_SUPPLIER"):
        raise HTTPException(409, f"Cannot extend pool in state '{state_up}'")

    ext_count = int(pool.get("extension_count", 0))
    max_ext = int(pool.get("max_extension_count", 2))
    if ext_count >= max_ext:
        raise HTTPException(409, f"Maximum extension limit ({max_ext}) reached for this pool")

    now = datetime.now(timezone.utc)
    prev_deadline = pool.get("closes_at") or now
    if isinstance(prev_deadline, datetime) and prev_deadline.tzinfo is None:
        prev_deadline = prev_deadline.replace(tzinfo=timezone.utc)

    base_time = max(now, prev_deadline)
    if new_deadline is not None:
        target_deadline = new_deadline if new_deadline.tzinfo else new_deadline.replace(tzinfo=timezone.utc)
    elif additional_days is not None and additional_days > 0:
        target_deadline = base_time + timedelta(days=int(additional_days))
    else:
        raise HTTPException(422, "Provide additional_days or new_deadline to extend collection")

    if target_deadline <= prev_deadline or target_deadline <= now:
        raise HTTPException(422, "New deadline must be in the future and after current deadline")

    max_ext_deadline = pool.get("max_extension_deadline")
    if isinstance(max_ext_deadline, datetime):
        if max_ext_deadline.tzinfo is None:
            max_ext_deadline = max_ext_deadline.replace(tzinfo=timezone.utc)
        if target_deadline > max_ext_deadline:
            raise HTTPException(422, f"New deadline cannot exceed maximum extension limit ({max_ext_deadline.isoformat()})")

    entry = PoolExtensionEntry(
        previous_deadline=prev_deadline,
        new_deadline=target_deadline,
        supplier_id=sup["_id"],
        reason=reason.strip(),
        timestamp=now,
    ).model_dump()

    updated = d.pools.find_one_and_update(
        {"_id": pid, "supplier_id": sup["_id"], "extension_count": {"$lt": max_ext}},
        {
            "$set": {"state": "EXTENDED", "closes_at": target_deadline, "decision_deadline": None, "updated_at": now},
            "$inc": {"extension_count": 1},
            "$push": {"extensions": entry},
        },
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        raise HTTPException(409, "Pool could not be extended")

    ledger.append(
        d,
        "supplier_pool_extended",
        {"pool_id": _id_str(pid), "supplier_id": _id_str(sup["_id"]), "new_deadline": target_deadline.isoformat(), "reason": reason.strip()},
        related_pool_id=pid,
    )
    _notify_users(
        d,
        _pool_household_user_ids(d, pid),
        title="Pool Collection Extended",
        message=f"Pool #{pid} ({pool.get('village')}) collection extended until {target_deadline.strftime('%d %b %I:%M %p')}.",
        metadata={"pool_id": _id_str(pid), "state": "EXTENDED"},
    )
    return {"ok": True, "pool": build_supplier_pool_view(d, updated, include_orders=True)}


def cancel_pool_by_supplier(
    d: Database,
    user: dict[str, Any],
    pool_id_raw: str,
    *,
    reason: str,
) -> dict[str, Any]:
    """Decision C: UNABLE TO FULFIL — cancel pool, cancel orders, release all wallet reservations atomically."""
    if not reason or len(reason.strip()) < 3:
        raise HTTPException(422, "A cancellation reason is required")

    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers sell directly without supplier pools.")
    pid = auth.parse_entity_id(pool_id_raw)
    pool = d.pools.find_one({"_id": pid, "supplier_id": sup["_id"]})
    if not pool:
        raise HTTPException(404, "Pool not found for your supplier account")

    state_up = str(pool.get("state", "")).upper()
    if state_up in ("IN_DELIVERY", "COMPLETED", "SETTLED", "CANCELLED", "FAILED"):
        raise HTTPException(409, f"Cannot cancel pool in state '{state_up}'")

    return execute_pool_cancellation_and_release(
        d,
        pool=pool,
        supplier_id=sup["_id"],
        reason=reason.strip(),
        decision_type="UNABLE_TO_FULFIL",
        target_state="CANCELLED",
    )


def execute_pool_cancellation_and_release(
    d: Database,
    *,
    pool: dict[str, Any],
    supplier_id: Optional[Any],
    reason: str,
    decision_type: str,
    target_state: str = "CANCELLED",
) -> dict[str, Any]:
    """Atomically cancel/fail a pool, cancel all unfulfilled orders, and release all wallet reservations."""
    pid = pool["_id"]
    now = datetime.now(timezone.utc)

    def _txn(session: Optional[ClientSession]) -> dict[str, Any]:
        updated_pool = d.pools.find_one_and_update(
            {"_id": pid, "state": {"$nin": ["CANCELLED", "cancelled", "FAILED", "failed", "COMPLETED", "completed", "SETTLED", "settled"]}},
            {
                "$set": {
                    "state": target_state,
                    "supplier_decision": decision_type,
                    "supplier_decision_at": now,
                    "cancellation_reason": reason,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
            session=session,
        )
        if not updated_pool:
            raise HTTPException(409, "Pool is already finalized or cancelled")

        orders = list(d.orders.find({"pool_id": pid, "status": {"$in": ["held", "confirmed"]}}, session=session))
        released_count = 0
        total_released_paise = 0

        for o in orders:
            res_paise = int(o.get("reserved_paise") or rupees_to_paise(o.get("hold", 0)))
            if res_paise > 0 and o.get("wallet_reserved"):
                wallet_svc.release_reservation_for_order(
                    d,
                    household_id=o["household_id"],
                    user_id=o.get("user_id"),
                    order_id=o["_id"],
                    pool_id=pid,
                    release_paise=res_paise,
                    idempotency_key=f"pool-cancel-{pid}-order-{o['_id']}:release",
                    description=f"Reservation released: Pool #{pid} cancelled ({reason})",
                    session=session,
                )
            d.orders.update_one(
                {"_id": o["_id"], "status": {"$in": ["held", "confirmed"]}},
                {"$set": {"status": "cancelled", "refunded": float(o.get("hold", 0)), "updated_at": now}},
                session=session,
            )
            d.payments.update_one(
                {"order_line_id": o["_id"], "status": {"$in": ["held", "reserved"]}},
                {"$set": {"refunded_amount": float(o.get("hold", 0)), "status": "refunded", "updated_at": now}},
                session=session,
            )
            released_count += 1
            total_released_paise += res_paise

        if supplier_id is not None:
            d.suppliers.update_one({"_id": supplier_id}, {"$inc": {"cancelled_orders": 1}}, session=session)
            d.supplier_cancellations.insert_one(
                {
                    "supplier_id": supplier_id,
                    "pool_id": pid,
                    "reason": reason,
                    "decision_type": decision_type,
                    "released_orders": released_count,
                    "created_at": now,
                },
                session=session,
            )

        return {"pool": updated_pool, "released_orders": released_count, "total_released_paise": total_released_paise}

    res = db.run_in_transaction(_txn)
    ledger.append(
        d,
        "supplier_pool_cancelled",
        {"pool_id": _id_str(pid), "supplier_id": _id_str(supplier_id), "reason": reason, "released_orders": res["released_orders"]},
        related_pool_id=pid,
    )
    _notify_users(
        d,
        _pool_household_user_ids(d, pid) if res["released_orders"] == 0 else [
            o.get("user_id") for o in d.orders.find({"pool_id": pid, "status": "cancelled"}, {"user_id": 1})
        ],
        title=f"Pool #{pid} Cancelled & Wallet Released",
        message=f"Pool #{pid} ({pool.get('village')}) was cancelled: {reason}. All reserved wallet amounts have been released.",
        metadata={"pool_id": _id_str(pid), "state": target_state},
    )
    return {
        "ok": True,
        "pool": build_supplier_pool_view(d, res["pool"], include_orders=True),
        "released_orders": res["released_orders"],
    }


def update_pool_delivery_stage(
    d: Database,
    user: dict[str, Any],
    pool_id_raw: str,
    *,
    stage: str,
) -> dict[str, Any]:
    """Update supplier delivery stage: PREPARING -> DISPATCHED -> DELIVERED_TO_PICKUP_POINT.

    Suppliers cannot mark household pickups as COMPLETED themselves; OTP verification is required.
    """
    sup = get_supplier_for_user(d, user, required=True)
    assert sup is not None
    if is_farmer_supplier(sup):
        raise HTTPException(403, "Categorised farmers sell directly without supplier pools.")
    pid = auth.parse_entity_id(pool_id_raw)
    pool = d.pools.find_one({"_id": pid, "supplier_id": sup["_id"]})
    if not pool:
        raise HTTPException(404, "Pool not found for your supplier account")

    target = stage.strip().upper()
    if target == "COMPLETED":
        raise HTTPException(403, "Households must complete pickup via OTP verification")
    if target not in ("PREPARING", "DISPATCHED", "DELIVERED_TO_PICKUP_POINT"):
        raise HTTPException(422, f"Invalid delivery stage '{stage}'")

    state_up = str(pool.get("state", "")).upper()
    if state_up not in ("CONFIRMED", "IN_DELIVERY"):
        raise HTTPException(409, f"Pool must be CONFIRMED or IN_DELIVERY to update delivery stage (current: {state_up})")

    now = datetime.now(timezone.utc)
    new_pool_state = "IN_DELIVERY" if target in ("DISPATCHED", "DELIVERED_TO_PICKUP_POINT") else state_up
    d.pools.update_one(
        {"_id": pid},
        {"$set": {"delivery_stage": target, "state": new_pool_state, "updated_at": now}},
    )

    deliv_status = "IN_TRANSIT" if target == "DISPATCHED" else ("READY_FOR_PICKUP" if target == "DELIVERED_TO_PICKUP_POINT" else "PENDING")
    d.deliveries.update_many(
        {"pool_id": pid, "supplier_id": sup["_id"], "delivery_status": {"$nin": ["DELIVERED", "CANCELLED"]}},
        {"$set": {"delivery_status": deliv_status, "updated_at": now}},
    )
    if target in ("DISPATCHED", "DELIVERED_TO_PICKUP_POINT"):
        d.orders.update_many(
            {"pool_id": pid, "status": "confirmed"},
            {"$set": {"status": "in_delivery", "updated_at": now}},
        )

    ledger.append(
        d,
        "pool_delivery_stage_updated",
        {"pool_id": _id_str(pid), "supplier_id": _id_str(sup["_id"]), "stage": target},
        related_pool_id=pid,
    )
    _notify_users(
        d,
        _pool_household_user_ids(d, pid),
        title=f"Delivery Update: {target.replace('_', ' ').title()}",
        message=f"Your Pool #{pid} ({pool.get('village')}) order is now {target.replace('_', ' ').lower()}.",
        metadata={"pool_id": _id_str(pid), "delivery_stage": target},
    )
    updated_pool = d.pools.find_one({"_id": pid}) or pool
    return {"ok": True, "pool": build_supplier_pool_view(d, updated_pool, include_orders=True)}
