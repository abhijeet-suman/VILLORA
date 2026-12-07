import { api } from './api';
import { saveAuthUser, type UserSummary } from './onboardingApi';

export interface SupplierProfile {
  id: string | number;
  user_id?: string | number | null;
  name: string;
  business_name: string;
  owner_name?: string | null;
  mobile_number?: string | null;
  contact_info?: string | null;
  address?: string | null;
  village_or_town?: string | null;
  district?: string | null;
  business_category?: string | null;
  products_supplied: string[];
  available_delivery_locations: string[];
  serviceable_clusters: Array<string | number>;
  rating: number;
  reliability_score: number;
  completed_orders: number;
  verification_status: 'PENDING' | 'VERIFIED' | 'REJECTED' | 'SUSPENDED';
  is_verified: boolean;
  is_active: boolean;
  is_categorised?: boolean;
  supplier_category?: string | null;
}

export interface SupplierPriceTier {
  min_qty: number;
  max_qty?: number | null;
  price_per_unit: number;
}

export interface SupplierProduct {
  id: string | number;
  supplier_id: string | number;
  product_id?: string | number | null;
  name: string;
  name_kn?: string | null;
  category: string;
  brand: string;
  unit: string;
  description?: string | null;
  images: string[];
  available_stock: number;
  reserved_stock: number;
  min_order_qty: number;
  max_supply_qty: number;
  delivery_available: boolean;
  delivery_fee: number;
  serviceable_clusters: Array<string | number>;
  serviceable_villages: string[];
  pricing_tiers: SupplierPriceTier[];
  is_active: boolean;
  out_of_stock: boolean;
  has_active_orders?: boolean;
}

export interface SupplierDashboardMetrics {
  total_products: number;
  active_products: number;
  pending_fulfilment_requests: number;
  active_deliveries: number;
  completed_orders: number;
  total_earnings: number;
  pending_settlements: number;
  rating: number;
  reliability_score: number;
}

export interface SupplierOrderAssignment {
  id: string | number;
  pool_id: string | number;
  supplier_id: string | number;
  supplier_product_id: string | number;
  product_name: string;
  brand: string;
  unit: string;
  village: string;
  total_qty: number;
  household_count: number;
  unit_price: number;
  pricing_tier_snapshot: SupplierPriceTier;
  delivery_fee: number;
  effective_unit_price: number;
  total_amount: number;
  status: string;
  delivery_deadline?: string | null;
  accepted_at?: string | null;
  rejected_at?: string | null;
  rejection_reason?: string | null;
  settlement_status: string;
  released_amount: number;
  pending_amount: number;
  current_available_stock: number;
  can_accept: boolean;
  created_at?: string | null;
}

export interface SupplierDeliveryGroup {
  assignment_id: string | number;
  pool_id: string | number;
  product_name: string;
  brand: string;
  unit: string;
  village: string;
  total_qty: number;
  collected_qty: number;
  collected_count: number;
  total_households: number;
  progress_pct: number;
  settlement_status: string;
  households: Array<{
    delivery_id: string | number;
    order_line_id: string;
    household_name: string;
    qty: number;
    unit: string;
    delivery_status: string;
    otp_verified_at?: string | null;
  }>;
}

export interface SupplierSettlementsResponse {
  summary: {
    total_order_value: number;
    amount_released: number;
    pending_amount: number;
  };
  orders: Array<{
    assignment_id: string | number;
    pool_id: string | number;
    product_name: string;
    brand: string;
    village: string;
    total_qty: number;
    unit: string;
    unit_price: number;
    delivery_fee: number;
    total_amount: number;
    released_amount: number;
    pending_amount: number;
    settlement_status: string;
    accepted_at?: string | null;
  }>;
  transactions: Array<{
    seq: number;
    etype: string;
    payload: Record<string, unknown>;
    ts: number | string;
    hash: string;
  }>;
}

export async function registerSupplierProfile(payload: {
  business_name: string;
  owner_name: string;
  mobile_number?: string;
  address: string;
  village_or_town: string;
  district: string;
  business_category: string;
  products_supplied: string[];
  available_delivery_locations: string[];
  serviceable_clusters: Array<string | number>;
  contact_info?: string;
  is_categorised?: boolean;
  supplier_category?: string | null;
}) {
  const res = await api<{ ok: boolean; supplier: SupplierProfile; user: UserSummary }>('/api/supplier/register', {
    method: 'POST',
    body: payload,
  });
  if (res.user) {
    saveAuthUser(res.user);
  }
  return res;
}

export async function fetchSupplierDashboard() {
  return api<{ supplier: SupplierProfile; metrics: SupplierDashboardMetrics }>('/api/supplier/dashboard');
}

export async function fetchSupplierProducts(params?: {
  q?: string;
  category?: string;
  status?: string;
  page?: number;
  page_size?: number;
}) {
  const qs = new URLSearchParams();
  if (params?.q) qs.set('q', params.q);
  if (params?.category) qs.set('category', params.category);
  if (params?.status) qs.set('status', params.status);
  if (params?.page) qs.set('page', String(params.page));
  if (params?.page_size) qs.set('page_size', String(params.page_size));
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return api<{ items: SupplierProduct[]; total: number; page: number; page_size: number }>(`/api/supplier/products${suffix}`);
}

export async function createSupplierProduct(payload: Omit<SupplierProduct, 'id' | 'supplier_id' | 'reserved_stock' | 'has_active_orders'>) {
  return api<{ ok: boolean; product: SupplierProduct }>('/api/supplier/products', {
    method: 'POST',
    body: payload,
  });
}

export async function updateSupplierProduct(
  productId: string | number,
  payload: Partial<Omit<SupplierProduct, 'id' | 'supplier_id' | 'reserved_stock' | 'has_active_orders'>>
) {
  return api<{ ok: boolean; product: SupplierProduct }>(`/api/supplier/products/${productId}`, {
    method: 'PATCH',
    body: payload,
  });
}

export async function deleteSupplierProduct(productId: string | number) {
  return api<{ ok: boolean; deleted_id: string }>(`/api/supplier/products/${productId}`, {
    method: 'DELETE',
  });
}

export async function fetchSupplierOrders(params?: {
  status?: string;
  product?: string;
  village?: string;
  date_from?: string;
  date_to?: string;
}) {
  const qs = new URLSearchParams();
  if (params?.status) qs.set('status', params.status);
  if (params?.product) qs.set('product', params.product);
  if (params?.village) qs.set('village', params.village);
  if (params?.date_from) qs.set('date_from', params.date_from);
  if (params?.date_to) qs.set('date_to', params.date_to);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return api<{ orders: SupplierOrderAssignment[] }>(`/api/supplier/orders${suffix}`);
}

export async function acceptSupplierOrder(assignmentId: string | number) {
  return api<{ ok: boolean; assignment: SupplierOrderAssignment }>(`/api/supplier/orders/${assignmentId}/accept`, {
    method: 'POST',
  });
}

export async function rejectSupplierOrder(assignmentId: string | number, reason: string) {
  return api<{ ok: boolean; rejected_assignment_id: string }>(`/api/supplier/orders/${assignmentId}/reject`, {
    method: 'POST',
    body: { reason },
  });
}

export async function fetchSupplierDeliveries() {
  return api<{ deliveries: SupplierDeliveryGroup[] }>('/api/supplier/deliveries');
}

export async function verifyDeliveryPickupOtp(deliveryId: string | number, otp: string) {
  return api<{
    ok: boolean;
    delivery_id: string;
    delivery_status: string;
    pool_progress: { delivered: number; total: number; all_delivered: boolean };
    released_70_amount: number;
  }>(`/api/supplier/deliveries/${deliveryId}/verify-otp`, {
    method: 'POST',
    body: { otp },
  });
}

export async function fetchSupplierSettlements() {
  return api<SupplierSettlementsResponse>('/api/supplier/settlements');
}

export async function releaseFinalSettlement(assignmentId: string | number) {
  return api<{ ok: boolean; settlement_status: string; released_30_amount: number; total_released: number }>(
    `/api/supplier/settlements/${assignmentId}/release-final`,
    { method: 'POST' }
  );
}

export async function verifyLedgerIntegrity() {
  return api<{ ok: boolean; broken_at: number | null }>('/api/ledger/verify');
}

export async function fetchVerifierSuppliers(status = 'ALL') {
  return api<{ suppliers: SupplierProfile[] }>(`/api/verifier/suppliers?status=${encodeURIComponent(status)}`);
}

export async function verifySupplierAccount(supplierId: string | number, status: 'VERIFIED' | 'REJECTED' | 'SUSPENDED', notes?: string) {
  return api<{ ok: boolean; supplier: SupplierProfile }>(`/api/verifier/suppliers/${supplierId}/verify`, {
    method: 'POST',
    body: { status, notes },
  });
}

export interface SupplierPoolOrderSummary {
  order_id: string | number;
  household_id: string | number;
  household_name: string;
  qty: number;
  unit: string;
  reserved_amount: number;
  final_amount: number;
  status: string;
  delivery_id?: string | number | null;
  delivery_status?: string | null;
  otp_verified_at?: string | null;
}

export interface SupplierPool {
  id: string | number;
  supplier_id: string | number;
  supplier_product_id?: string | number | null;
  product_id: string | number;
  product: string;
  brand: string;
  unit: string;
  village: string;
  cluster_id?: string | number | null;
  state: string;
  delivery_stage?: string | null;
  minimum_quantity: number;
  maximum_quantity?: number | null;
  total_qty: number;
  households: number;
  order_count: number;
  progress_pct: number;
  moq_reached: boolean;
  shop_price: number;
  current_unit_price: number;
  total_order_value: number;
  next_tier_qty?: number | null;
  next_tier_price?: number | null;
  opens_at?: string | null;
  closes_at?: string | null;
  target_reached_at?: string | null;
  additional_collection_days: number;
  extension_count: number;
  max_extension_count: number;
  max_extension_deadline?: string | null;
  expected_delivery_hours: number;
  expected_delivery_at?: string | null;
  decision_deadline?: string | null;
  supplier_decision?: string | null;
  supplier_decision_at?: string | null;
  cancellation_reason?: string | null;
  instructions?: string | null;
  parent_offering_id?: string | number | null;
  aggregation_group_id?: string | number | null;
  is_area_instance?: boolean;
  orders?: SupplierPoolOrderSummary[];
}

export interface SupplierPoolOfferingArea {
  pool_id: string | number;
  village: string;
  total_qty: number;
  minimum_quantity: number;
  households: number;
  order_count: number;
  progress_pct: number;
  moq_reached: boolean;
  state: string;
  delivery_stage?: string | null;
  closes_at?: string | null;
  current_unit_price?: number;
}

export interface SupplierPoolOffering {
  parent_offering_id: string | number;
  aggregation_group_id?: string | number | null;
  product: string;
  brand: string;
  unit: string;
  shop_price: number;
  minimum_quantity: number;
  maximum_quantity?: number | null;
  target_villages: string[];
  area_count: number;
  combined_qty: number;
  combined_households: number;
  combined_orders: number;
  moq_reached_count: number;
  created_at?: string | null;
  areas: SupplierPoolOfferingArea[];
}

export interface CreateSupplierPoolInput {
  supplier_product_id: string | number;
  brand?: string;
  cluster_id?: string | number;
  village?: string;
  villages?: string[];
  minimum_quantity: number;
  maximum_quantity: number;
  quantity_unit?: string;
  collection_duration_days: number;
  additional_collection_days?: number;
  max_extension_count?: number;
  expected_delivery_hours?: number;
  instructions?: string;
  pricing_tiers?: SupplierPriceTier[];
  base_price?: number;
}

export interface ForecastBrandSplit {
  catalogue_id: string;
  brand: string;
  brand_tier: string;
  pred_brand_share: number;
  pred_brand_qty: number;
  co_load_piggyback: boolean;
}

export interface ForecastDynamicTierStatus {
  current_unit_price: number | null;
  next_tier_qty: number | null;
  next_tier_price: number | null;
  remaining_to_next_tier: number | null;
  can_bridge_with_flex: boolean;
  tiers: Array<{ from_qty: number; to_qty?: number | null; price: number }>;
}

export interface ForecastProductItem {
  product_group: string;
  unit: string;
  pool_cadence: string;
  pool_window_days: number;
  pre_order_lead_days: number;
  pred_active_prob: number;
  pred_qty: number;
  pred_flex_share: number;
  pred_flex_qty: number;
  dynamic_tier_status?: ForecastDynamicTierStatus | null;
  brands: ForecastBrandSplit[];
}

export interface VillageForecastResponse {
  village_id: string;
  village_name: string;
  village_type: string;
  verified_households: number;
  year_month: string;
  model: string;
  forecasts: ForecastProductItem[];
}

export async function fetchVillageForecast(villageId: string, yearMonth?: string) {
  const qs = yearMonth ? `?year_month=${encodeURIComponent(yearMonth)}` : '';
  return api<VillageForecastResponse>(`/api/forecast/${encodeURIComponent(villageId)}${qs}`);
}

export interface SupplierCancellation {
  id: string | number;
  pool_id: string | number;
  reason: string;
  decision_type: string;
  released_orders: number;
  created_at: string;
}

export async function fetchSupplierPools(state?: string) {
  const q = state && state !== 'ALL' ? `?state=${encodeURIComponent(state)}` : '';
  return api<{ pools: SupplierPool[]; offerings?: SupplierPoolOffering[] }>(`/api/supplier/pools${q}`);
}

export async function createSupplierPool(payload: CreateSupplierPoolInput) {
  return api<{ ok: boolean; pool: SupplierPool; pools?: SupplierPool[]; parent_offering?: Record<string, unknown> }>('/api/supplier/pools', {
    method: 'POST',
    body: payload,
  });
}

export async function confirmSupplierPool(poolId: string | number, expectedDeliveryAt?: string) {
  return api<{ ok: boolean; pool: SupplierPool }>(`/api/supplier/pools/${poolId}/confirm`, {
    method: 'POST',
    body: expectedDeliveryAt ? { expected_delivery_at: expectedDeliveryAt } : {},
  });
}

export async function extendSupplierPool(poolId: string | number, reason: string, additionalDays: number) {
  return api<{ ok: boolean; pool: SupplierPool }>(`/api/supplier/pools/${poolId}/extend`, {
    method: 'POST',
    body: { reason, additional_days: additionalDays },
  });
}

export async function cancelSupplierPool(poolId: string | number, reason: string) {
  return api<{ ok: boolean; pool: SupplierPool; released_orders: number }>(`/api/supplier/pools/${poolId}/cancel`, {
    method: 'POST',
    body: { reason },
  });
}

export async function updatePoolDeliveryStage(poolId: string | number, stage: 'PREPARING' | 'DISPATCHED' | 'DELIVERED_TO_PICKUP_POINT') {
  return api<{ ok: boolean; pool: SupplierPool }>(`/api/supplier/pools/${poolId}/delivery-stage`, {
    method: 'POST',
    body: { stage },
  });
}

export async function fetchSupplierCancellations() {
  return api<{ cancellations: SupplierCancellation[] }>('/api/supplier/cancellations');
}
