"""API routes for supplier registration, catalogue management, matching, fulfilment, and settlements."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from pymongo.database import Database

from . import auth, db
from .services import supplier, supplier_dashboard, supplier_pools
from .services.onboarding import _serialize

router = APIRouter(prefix="/api", tags=["supplier-catalogue"])


class SupplierRegisterIn(BaseModel):
    business_name: str = Field(..., min_length=2, max_length=160)
    owner_name: str = Field(..., min_length=2, max_length=120)
    mobile_number: Optional[str] = None
    address: str = Field(..., min_length=3, max_length=300)
    village_or_town: str = Field(..., min_length=2, max_length=120)
    district: str = Field(..., min_length=2, max_length=100)
    business_category: str = Field(default="General Groceries", min_length=2, max_length=120)
    products_supplied: list[str] = Field(default_factory=list)
    available_delivery_locations: list[str] = Field(default_factory=list)
    serviceable_clusters: list[Any] = Field(default_factory=list)
    contact_info: Optional[str] = Field(default=None, max_length=250)
    is_categorised: Optional[bool] = None
    supplier_category: Optional[str] = Field(default=None, max_length=64)


class SupplierVerifyIn(BaseModel):
    status: str = Field(..., pattern=r"^(VERIFIED|REJECTED|SUSPENDED|PENDING)$")
    notes: Optional[str] = Field(default=None, max_length=500)


class PriceTierIn(BaseModel):
    min_qty: float = Field(..., gt=0)
    max_qty: Optional[float] = Field(default=None, gt=0)
    price_per_unit: float = Field(..., gt=0)


class SupplierProductIn(BaseModel):
    product_id: Optional[Any] = None
    name: str = Field(..., min_length=1, max_length=160)
    name_kn: Optional[str] = Field(default=None, max_length=160)
    category: str = Field(default="Daily essentials", min_length=1, max_length=80)
    brand: str = Field(default="Standard", min_length=1, max_length=100)
    unit: str = Field(..., min_length=1, max_length=32)
    description: Optional[str] = Field(default=None, max_length=1000)
    images: list[str] = Field(default_factory=list)
    available_stock: float = Field(default=0.0, ge=0)
    min_order_qty: float = Field(default=1.0, gt=0)
    max_supply_qty: float = Field(default=10000.0, gt=0)
    delivery_available: bool = Field(default=True)
    delivery_fee: float = Field(default=0.0, ge=0)
    serviceable_clusters: list[Any] = Field(default_factory=list)
    serviceable_villages: list[str] = Field(default_factory=list)
    pricing_tiers: list[PriceTierIn] = Field(default_factory=list)
    base_price: Optional[float] = Field(default=None, gt=0)
    is_active: bool = Field(default=True)
    out_of_stock: bool = Field(default=False)


class SupplierProductPatchIn(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=160)
    name_kn: Optional[str] = Field(default=None, max_length=160)
    category: Optional[str] = Field(default=None, min_length=1, max_length=80)
    brand: Optional[str] = Field(default=None, min_length=1, max_length=100)
    unit: Optional[str] = Field(default=None, min_length=1, max_length=32)
    description: Optional[str] = Field(default=None, max_length=1000)
    images: Optional[list[str]] = None
    available_stock: Optional[float] = Field(default=None, ge=0)
    min_order_qty: Optional[float] = Field(default=None, gt=0)
    max_supply_qty: Optional[float] = Field(default=None, gt=0)
    delivery_available: Optional[bool] = None
    delivery_fee: Optional[float] = Field(default=None, ge=0)
    serviceable_clusters: Optional[list[Any]] = None
    serviceable_villages: Optional[list[str]] = None
    pricing_tiers: Optional[list[PriceTierIn]] = None
    is_active: Optional[bool] = None
    out_of_stock: Optional[bool] = None


class RejectOrderIn(BaseModel):
    reason: str = Field(default="Unable to fulfil at this time", min_length=2, max_length=500)


class VerifyOtpDeliveryIn(BaseModel):
    otp: str = Field(..., min_length=4, max_length=10)


class CreateSupplierPoolIn(BaseModel):
    supplier_product_id: Any
    brand: Optional[str] = None
    cluster_id: Optional[Any] = None
    village: Optional[str] = None
    villages: Optional[list[str]] = None
    minimum_quantity: float = Field(..., gt=0)
    maximum_quantity: float = Field(..., gt=0)
    quantity_unit: Optional[str] = None
    collection_duration_days: int = Field(default=3, ge=1, le=60)
    additional_collection_days: int = Field(default=0, ge=0, le=14)
    max_extension_count: int = Field(default=2, ge=0, le=5)
    expected_delivery_hours: int = Field(default=24, ge=1, le=720)
    opens_at: Optional[str] = None
    closes_at: Optional[str] = None
    instructions: Optional[str] = Field(default=None, max_length=1000)
    pricing_tiers: Optional[list[PriceTierIn]] = None
    base_price: Optional[float] = Field(default=None, gt=0)


class ConfirmPoolIn(BaseModel):
    expected_delivery_at: Optional[str] = None


class ExtendPoolIn(BaseModel):
    reason: str = Field(..., min_length=3, max_length=500)
    additional_days: Optional[int] = Field(default=None, ge=1, le=14)
    new_deadline: Optional[str] = None


class CancelPoolIn(BaseModel):
    reason: str = Field(..., min_length=3, max_length=500)


class DeliveryStageIn(BaseModel):
    stage: str = Field(..., pattern=r"^(PREPARING|DISPATCHED|DELIVERED_TO_PICKUP_POINT|COMPLETED)$")


@router.post("/supplier/register")
def register_supplier_profile(
    body: SupplierRegisterIn,
    user: dict[str, Any] = Depends(auth.get_current_user),
    d: Database = Depends(db.get_db),
):
    sup = supplier.register_or_update_supplier(
        d,
        user,
        business_name=body.business_name,
        owner_name=body.owner_name,
        mobile_number=body.mobile_number,
        address=body.address,
        village_or_town=body.village_or_town,
        district=body.district,
        business_category=body.business_category,
        products_supplied=body.products_supplied,
        available_delivery_locations=body.available_delivery_locations,
        serviceable_clusters=body.serviceable_clusters,
        contact_info=body.contact_info,
        is_categorised=body.is_categorised,
        supplier_category=body.supplier_category,
    )
    updated_user = d.users.find_one({"_id": user["_id"]})
    user_out = auth.sanitize_user(updated_user or user)
    user_out["is_farmer"] = supplier.is_farmer_supplier(sup)
    return {"ok": True, "supplier": sup, "user": user_out}


@router.get("/supplier/profile")
def get_supplier_profile(
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    sup = supplier.get_supplier_for_user(d, user, required=True)
    return {"supplier": _serialize(sup)}


@router.get("/supplier/dashboard")
def supplier_dashboard_overview(
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier_dashboard.get_supplier_dashboard_overview(d, user)


@router.get("/supplier/products")
def list_my_products(
    q: Optional[str] = None,
    category: Optional[str] = None,
    status: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier.list_supplier_products(d, user, q=q, category=category, status=status, page=page, page_size=page_size)


@router.post("/supplier/products")
def add_my_product(
    body: SupplierProductIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return {"ok": True, "product": supplier.create_supplier_product(d, user, body.model_dump())}


@router.patch("/supplier/products/{product_id}")
def edit_my_product(
    product_id: str,
    body: SupplierProductPatchIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return {"ok": True, "product": supplier.update_supplier_product(d, user, product_id, body.model_dump(exclude_unset=True))}


@router.delete("/supplier/products/{product_id}")
def remove_my_product(
    product_id: str,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier.delete_supplier_product(d, user, product_id)


@router.get("/supplier/orders")
def list_my_orders(
    status: Optional[str] = None,
    product: Optional[str] = None,
    village: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return {
        "orders": supplier_dashboard.list_supplier_orders(
            d,
            user,
            status=status,
            product=product,
            village=village,
            date_from=date_from,
            date_to=date_to,
        )
    }


@router.post("/supplier/orders/{assignment_id}/accept")
def accept_order(
    assignment_id: str,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier.accept_supplier_assignment(d, user, assignment_id)


@router.post("/supplier/orders/{assignment_id}/reject")
def reject_order(
    assignment_id: str,
    body: RejectOrderIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier.reject_supplier_assignment(d, user, assignment_id, reason=body.reason)


@router.get("/supplier/deliveries")
def list_my_deliveries(
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return {"deliveries": supplier_dashboard.list_supplier_active_deliveries(d, user)}


@router.post("/supplier/deliveries/{delivery_id}/verify-otp")
def verify_household_pickup_otp(
    delivery_id: str,
    body: VerifyOtpDeliveryIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier.verify_delivery_otp(d, user, delivery_id, body.otp)


@router.get("/supplier/settlements")
def my_settlements(
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier_dashboard.get_supplier_earnings_and_settlements(d, user)


@router.post("/supplier/settlements/{assignment_id}/release-final")
def release_final_30(
    assignment_id: str,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier.release_final_settlement(d, user, assignment_id)


@router.get("/verifier/suppliers")
def list_suppliers_for_verifier(
    status: Optional[str] = None,
    verifier: dict[str, Any] = Depends(auth.require_verifier),
    d: Database = Depends(db.get_db),
):
    query: dict[str, Any] = {}
    if status and status.upper() != "ALL":
        query["verification_status"] = status.upper()
    return {"suppliers": [_serialize(s) for s in d.suppliers.find(query).sort("_id", -1)]}


@router.post("/verifier/suppliers/{supplier_id}/verify")
def verify_supplier_endpoint(
    supplier_id: str,
    body: SupplierVerifyIn,
    verifier: dict[str, Any] = Depends(auth.require_verifier),
    d: Database = Depends(db.get_db),
):
    return {
        "ok": True,
        "supplier": supplier.verify_supplier_status(
            d,
            supplier_id=supplier_id,
            verifier=verifier,
            status=body.status,
            notes=body.notes,
        ),
    }


@router.get("/catalogue/suppliers")
def discover_supplier_catalogue(
    category: Optional[str] = None,
    q: Optional[str] = None,
    d: Database = Depends(db.get_db),
):
    verified_ids = [
        s["_id"]
        for s in d.suppliers.find(
            {"is_active": True, "$or": [{"verification_status": "VERIFIED"}, {"is_verified": True}]},
            {"_id": 1, "business_name": 1, "name": 1, "rating": 1},
        )
    ]
    query: dict[str, Any] = {"supplier_id": {"$in": verified_ids}, "is_active": True, "listing_type": {"$ne": "FARMER_PRODUCE"}}
    if category and category.lower() != "all":
        query["category"] = category
    rows = list(d.supplier_products.find(query).sort("_id", -1))
    if q and q.strip():
        needle = q.strip().lower()
        rows = [r for r in rows if needle in f"{r.get('name', '')} {r.get('brand', '')} {r.get('category', '')}".lower()]
    return {"items": [_serialize(r) for r in rows]}


@router.get("/supplier/pools")
def list_my_supplier_pools(
    state: Optional[str] = None,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    pools_list = supplier_pools.list_supplier_pools(d, user, state_filter=state)
    offerings = supplier_pools.group_pools_by_offering(d, pools_list)
    return {"pools": pools_list, "offerings": offerings}


@router.post("/supplier/pools")
def create_my_supplier_pool(
    body: CreateSupplierPoolIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    res = supplier_pools.create_supplier_pool_offering(d, user, body.model_dump())
    return {
        "ok": True,
        "pool": res["pools"][0],
        "pools": res["pools"],
        "parent_offering": res["parent_offering"],
    }


@router.get("/supplier/pools/{pool_id}")
def get_my_supplier_pool(
    pool_id: str,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    sup = supplier.get_supplier_for_user(d, user, required=True)
    assert sup is not None
    pid = auth.parse_entity_id(pool_id)
    p = d.pools.find_one({"_id": pid, "supplier_id": sup["_id"]})
    if not p:
        from fastapi import HTTPException
        raise HTTPException(404, "Pool not found")
    return {"pool": supplier_pools.build_supplier_pool_view(d, p, include_orders=True)}


@router.post("/supplier/pools/{pool_id}/confirm")
def confirm_my_supplier_pool(
    pool_id: str,
    body: ConfirmPoolIn = ConfirmPoolIn(),
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    from datetime import datetime
    eta = datetime.fromisoformat(body.expected_delivery_at.replace("Z", "+00:00")) if body.expected_delivery_at else None
    return supplier_pools.confirm_pool_fulfilment(d, user, pool_id, expected_delivery_at=eta)


@router.post("/supplier/pools/{pool_id}/extend")
def extend_my_supplier_pool(
    pool_id: str,
    body: ExtendPoolIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    from datetime import datetime
    nd = datetime.fromisoformat(body.new_deadline.replace("Z", "+00:00")) if body.new_deadline else None
    return supplier_pools.extend_pool_collection(
        d,
        user,
        pool_id,
        reason=body.reason,
        additional_days=body.additional_days,
        new_deadline=nd,
    )


@router.post("/supplier/pools/{pool_id}/cancel")
def cancel_my_supplier_pool(
    pool_id: str,
    body: CancelPoolIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier_pools.cancel_pool_by_supplier(d, user, pool_id, reason=body.reason)


@router.post("/supplier/pools/{pool_id}/delivery-stage")
def update_my_pool_delivery_stage(
    pool_id: str,
    body: DeliveryStageIn,
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    return supplier_pools.update_pool_delivery_stage(d, user, pool_id, stage=body.stage)


@router.get("/supplier/cancellations")
def list_my_cancellations(
    user: dict[str, Any] = Depends(auth.require_supplier),
    d: Database = Depends(db.get_db),
):
    sup = supplier.get_supplier_for_user(d, user, required=True)
    assert sup is not None
    rows = list(d.supplier_cancellations.find({"supplier_id": sup["_id"]}).sort("created_at", -1))
    return {"cancellations": [_serialize(r) for r in rows]}
