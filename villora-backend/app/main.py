import asyncio
import os, time
from contextlib import asynccontextmanager
from typing import Any, Optional
from bson import ObjectId
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError
from . import auth, db, ledger, ws
from .auction import next_tier, unit_price
from .routes_admin import router as admin_router
from .routes_catalog import router as catalog_router
from .routes_farmer import router as farmer_router
from .routes_forecast import router as forecast_router
from .routes_onboarding import router as onboarding_router
from .routes_shg import router as shg_router
from .routes_supplier import router as supplier_router
from .routes_wallet import router as wallet_router
from .features.demand_capture.db.mongo_repo import MongoDemandRepository
from .features.demand_capture.router import router as demand_router, set_repository
from .services import catalog
from .services import scheduler as scheduler_svc
from .services import supplier as supplier_svc

@asynccontextmanager
async def lifespan(_app: FastAPI):
    auth.validate_auth_secret()
    db.init()
    ws.manager.set_loop(asyncio.get_running_loop())
    # Run an immediate deadline catch-up on startup in case deadlines expired while offline
    try:
        scheduler_svc.process_pool_deadlines(db.database())
    except Exception:
        pass
    stop_event = asyncio.Event()
    task = asyncio.create_task(scheduler_svc.deadline_worker_loop(stop_event, interval_seconds=20.0))
    try:
        yield
    finally:
        stop_event.set()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Villora API", lifespan=lifespan)
_cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS", "http://localhost:5173").split(",")
    if origin.strip()
]
_cors_regex = os.environ.get("CORS_REGEX", r"https://.*\.vercel\.app")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
api = APIRouter(prefix="/api")
LIVE = ["held", "confirmed", "in_delivery", "delivered", "completed", "charged"]  # order statuses that count toward the basket
VIEWER_TTL_SECONDS = 15.0
_POOL_VIEWERS: dict[str, dict[str, float]] = {}


def _prune_and_count_viewers(pid) -> int:
    key = str(pid)
    bucket = _POOL_VIEWERS.get(key)
    if not bucket:
        return 0
    now = time.monotonic()
    stale = [vid for vid, ts in bucket.items() if now - ts > VIEWER_TTL_SECONDS]
    for vid in stale:
        bucket.pop(vid, None)
    return len(bucket)


class PresenceIn(BaseModel):
    viewer_id: str


# startup handled by lifespan above


class OrderIn(BaseModel):
    household_id: Optional[int] = None
    qty: float
    limit_price: Optional[float] = None
    idempotency_key: Optional[str] = None


class FailPoolIn(BaseModel):
    reason: str = "No eligible supplier available"


def jsonable(doc):
    """Mongo doc -> API dict: _id becomes id, ObjectIds become strings."""
    out = {("id" if k == "_id" else k): (str(v) if isinstance(v, ObjectId) else v) for k, v in doc.items()}
    return out


# ---------- helpers: live basket total, place order ----------

def basket(d, pid):
    """Rule 2: never stored, always summed from orders."""
    r = next(d.orders.aggregate([
        {"$match": {"pool_id": pid, "status": {"$in": LIVE}}},
        {"$group": {"_id": None, "total_qty": {"$sum": "$qty"}, "order_count": {"$sum": 1},
                    "hset": {"$addToSet": "$household_id"}}},
    ]), None)
    return (r["total_qty"], len(r["hset"]), r["order_count"]) if r else (0, 0, 0)


def _recent_pool_activities(d, pid, unit: str):
    rows = list(d.orders.find({"pool_id": pid, "status": {"$in": LIVE}}).sort("created_at", -1).limit(8))
    if not rows:
        return []
    fids = [r["family_id"] for r in rows if r.get("family_id") is not None]
    hids = [r["household_id"] for r in rows if r.get("household_id") is not None]
    fams = {f["_id"]: f.get("family_name") for f in d.families.find({"_id": {"$in": fids}}, {"family_name": 1})} if fids else {}
    hhs = {h["_id"]: h.get("name") for h in d.households.find({"_id": {"$in": hids}}, {"name": 1})} if hids else {}
    out = []
    for r in rows:
        label = fams.get(r.get("family_id")) or hhs.get(r.get("household_id")) or f"Family #{r.get('household_id')}"
        out.append({
            "id": str(r["_id"]),
            "type": "joined",
            "household_name": label,
            "qty": r["qty"],
            "unit": unit,
            "created_at": r.get("created_at"),
        })
    return out


def pool_view(d, p):
    q, n, oc = basket(d, p["_id"])
    prod = d.products.find_one({"_id": p["product_id"]}) or {}
    tiers = p.get("tiers", [])
    nq, npz = next_tier(tiers, q)
    remaining = max(0.0, round(nq - q, 2)) if nq is not None else None
    last_tier_qty = max((t.get("from_qty", 0) for t in tiers), default=300)
    target_qty = max(last_tier_qty, 50)
    state_upper = str(p.get("state", "open")).upper()
    unit = p.get("quantity_unit") or prod.get("unit") or "unit"
    award_info = p.get("award") if state_upper in ("AWARDED", "IN_DELIVERY", "SETTLED") else None
    return {
        "id": str(p["_id"]) if isinstance(p["_id"], ObjectId) else p["_id"],
        "village": p["village"],
        "cluster_id": str(p["cluster_id"]) if isinstance(p.get("cluster_id"), ObjectId) else p.get("cluster_id"),
        "product_id": str(p["product_id"]) if isinstance(p["product_id"], ObjectId) else p["product_id"],
        "product": prod.get("name_en") or prod.get("name"),
        "product_kn": prod.get("name_kn"),
        "description": prod.get("description") or prod.get("description_en"),
        "description_kn": prod.get("description_kn"),
        "brand": p.get("brand") or prod.get("brand") or "Standard",
        "category": prod.get("category", "groceries"),
        "images": prod.get("images", []),
        "unit": unit,
        "state": state_upper,
        "opens_at": p.get("opens_at"),
        "closes_at": p.get("closes_at"),
        "minimum_demand": p.get("minimum_demand", 0),
        "maximum_demand": p.get("maximum_demand"),
        "target_reached_at": p.get("target_reached_at"),
        "additional_collection_days": p.get("additional_collection_days", 0),
        "supplier_decision": p.get("supplier_decision"),
        "expected_delivery_at": p.get("expected_delivery_at"),
        "delivery_stage": p.get("delivery_stage"),
        "instructions": p.get("instructions"),
        "target_qty": target_qty,
        "shop_price": p["shop_price"],
        "total_qty": q,
        "households": n,
        "order_count": oc,
        "current_unit_price": unit_price(tiers, q),
        "next_tier_qty": nq,
        "next_tier_price": npz,
        "remaining_to_next_tier": remaining,
        "tiers": tiers,
        "award": award_info,
        "recent_activities": _recent_pool_activities(d, p["_id"], unit),
        "active_viewers": _prune_and_count_viewers(p["_id"]),
    }


def get_pool(d, pid):
    p = d.pools.find_one({"_id": pid})
    if not p:
        raise HTTPException(404, "pool not found")
    return p


# ---------- routes ----------

@api.get("/health")
def health(d=Depends(db.get_db)):
    d.command("ping")
    return {"ok": True}


@api.get("/products")
def products(d=Depends(db.get_db)):
    return [jsonable(p) for p in d.products.find().sort("_id", 1)]


@api.get("/households")
def households(village: Optional[str] = None, d=Depends(db.get_db)):
    return [jsonable(h) for h in d.households.find({"village": village} if village else {}).sort("_id", 1)]


@api.get("/pools")
def pools(d=Depends(db.get_db)):
    return [pool_view(d, p) for p in d.pools.find().sort("_id", 1)]


@api.get("/pools/{pid}")
def pool(pid: int, d=Depends(db.get_db)):
    return pool_view(d, get_pool(d, pid))


@api.post("/pools/{pid}/presence")
def pool_presence_ping(pid: int, body: PresenceIn, d=Depends(db.get_db)):
    get_pool(d, pid)
    key = str(pid)
    bucket = _POOL_VIEWERS.setdefault(key, {})
    bucket[body.viewer_id] = time.monotonic()
    return {"active_viewers": _prune_and_count_viewers(pid)}


@api.delete("/pools/{pid}/presence")
def pool_presence_leave(pid: int, viewer_id: str):
    key = str(pid)
    bucket = _POOL_VIEWERS.get(key)
    if bucket:
        bucket.pop(viewer_id, None)
    return {"active_viewers": _prune_and_count_viewers(pid)}


@api.post("/pools/{pid}/orders")
def order(
    pid: int,
    o: OrderIn,
    idempotency_key_header: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    user: dict[str, Any] = Depends(auth.get_current_user),
    d=Depends(db.get_db),
):
    ctx = catalog.resolve_user_cluster_context(d, user)
    fam = ctx.get("family")
    if o.household_id is not None and fam and fam.get("household_id") != o.household_id:
        raise HTTPException(403, "You can only place orders for your own verified household")
    hdr_idem = idempotency_key_header if isinstance(idempotency_key_header, str) else None
    idem = o.idempotency_key or hdr_idem
    res = catalog.join_pool_for_verified_family(
        d,
        user=user,
        pool_id=str(pid),
        qty=o.qty,
        limit_price=o.limit_price,
        idempotency_key=idem,
    )
    return pool_view(d, get_pool(d, pid)) | {
        "order_id": res["order_id"],
        "payment_id": res.get("payment_id"),
        "hold_amount": res.get("hold_amount"),
        "idempotent_replay": res.get("idempotent_replay", False),
    }


@api.post("/pools/{pid}/close")
def close(pid: int, d=Depends(db.get_db)):
    """Close demand collection for a pool and deterministically match it against verified supplier catalogues."""
    get_pool(d, pid)
    ledger.append(d, "pool_closed_for_orders", {"pool": pid})
    return supplier_svc.match_pool_to_supplier(d, pid)


@api.post("/pools/{pid}/retry-match")
def retry_match(pid: int, d=Depends(db.get_db)):
    """Retry deterministic supplier catalogue matching for a pool in PENDING_MATCH."""
    return supplier_svc.match_pool_to_supplier(d, pid)


@api.post("/pools/{pid}/fail")
def fail_pool(pid: int, body: FailPoolIn = FailPoolIn(), d=Depends(db.get_db)):
    """Mark a pool as FAILED and refund all held orders & payments."""
    return supplier_svc.fail_pool_and_refund(d, pid, reason=body.reason)


@api.get("/pools/{pid}/orders")
def orders(pid: int, d=Depends(db.get_db)):
    return [jsonable(o) for o in d.orders.find({"pool_id": pid}).sort("_id", 1)]


@api.get("/ledger")
def ledger_list(d=Depends(db.get_db)):
    return [jsonable({k: v for k, v in r.items() if k != "_id"}) | {"id": r["seq"]} for r in d.ledger.find().sort("seq", 1)]


@api.get("/ledger/verify")
def ledger_verify(d=Depends(db.get_db)):
    return ledger.verify(d)


@api.post("/dev/reset")
def reset():
    if os.environ.get("DEV", "1") != "1":
        raise HTTPException(403, "disabled")
    db.init(reset=True)
    return {"ok": True}


app.include_router(api)
app.include_router(onboarding_router)
app.include_router(catalog_router)
app.include_router(supplier_router)
app.include_router(farmer_router)
app.include_router(forecast_router)
app.include_router(shg_router)
app.include_router(wallet_router)
set_repository(MongoDemandRepository())
app.include_router(demand_router)
app.include_router(admin_router)
app.include_router(ws.router)
