import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  Bell,
  CheckCircle2,
  ChevronRight,
  ClipboardList,
  Clock,
  Edit3,
  FileText,
  History,
  IndianRupee,
  Layers,
  LayoutDashboard,
  LogOut,
  MapPin,
  Menu,
  Moon,
  Package,
  Plus,
  RefreshCw,
  Search,
  Send,
  ShieldCheck,
  Sparkles,
  Star,
  Sun,
  Trash2,
  Truck,
  X,
  XCircle,
} from 'lucide-react';
import { COPY, LANGUAGE_OPTIONS, type AppLanguage } from '../data/i18n';
import { logoutSession } from '../lib/onboardingApi';
import {
  acceptSupplierOrder,
  createSupplierProduct,
  deleteSupplierProduct,
  fetchSupplierCancellations,
  fetchSupplierDashboard,
  fetchSupplierDeliveries,
  fetchSupplierOrders,
  fetchSupplierPools,
  fetchSupplierProducts,
  fetchSupplierSettlements,
  rejectSupplierOrder,
  releaseFinalSettlement,
  updateSupplierProduct,
  verifyDeliveryPickupOtp,
  verifyLedgerIntegrity,
  type SupplierCancellation,
  type SupplierDashboardMetrics,
  type SupplierDeliveryGroup,
  type SupplierOrderAssignment,
  type SupplierPool,
  type SupplierPriceTier,
  type SupplierProduct,
  type SupplierProfile,
  type SupplierSettlementsResponse,
} from '../lib/supplierApi';
import { SupplierPoolsTab } from '../components/supplier/SupplierPoolsTab';
import { SupplierForecastTab } from '../components/supplier/SupplierForecastTab';
import { BrandLogo } from '../components/BrandLogo';
import { HalliSantheLoader } from '../components/HalliSantheLoader';
import { useRealtime } from '../hooks/useRealtime';
import '../styles/villager.css';
import '../styles/supplierPortal.css';

interface SupplierDashboardPageProps {
  lang: AppLanguage;
  onLangChange: (lang: AppLanguage) => void;
  onNavigate: (to: string) => void;
}

type TabKey = 'overview' | 'pools' | 'forecast' | 'catalogue' | 'orders' | 'deliveries' | 'settlements' | 'history';

interface BabajiChatMsg {
  id: number;
  sender: 'babaji' | 'user';
  text: string;
  time: string;
}

const UNIT_OPTIONS = [
  { value: 'litre', label: 'Litre' },
  { value: 'ml', label: 'Millilitre (ml)' },
  { value: 'kg', label: 'Kilogram (kg)' },
  { value: 'gram', label: 'Gram (g)' },
  { value: 'piece', label: 'Piece' },
  { value: 'packet', label: 'Packet' },
  { value: 'box', label: 'Box' },
  { value: 'dozen', label: 'Dozen' },
  { value: 'bag', label: 'Bag' },
  { value: 'pack', label: 'Pack' },
];

const CATEGORY_OPTIONS = [
  'Milk and dairy',
  'Cooking oil',
  'Rice and grains',
  'Pulses',
  'Vegetables',
  'Daily essentials',
  'Other available village products',
];

function statusColor(status: string): string {
  const s = status.toUpperCase();
  if (s === 'VERIFIED' || s === 'COMPLETED' || s === 'DELIVERED' || s === 'RELEASED_100') return '#15803d';
  if (s === 'PENDING_ACCEPTANCE' || s === 'PENDING' || s === 'PARTIAL_70') return '#b45309';
  if (s === 'IN_DELIVERY' || s === 'ACCEPTED' || s === 'READY_FOR_PICKUP') return '#0369a1';
  if (s === 'REJECTED' || s === 'SUSPENDED' || s === 'CANCELLED') return '#b91c1c';
  return '#475569';
}

export function SupplierDashboardPage({ lang, onLangChange, onNavigate }: SupplierDashboardPageProps) {
  const t = COPY[lang];
  const [tab, setTab] = useState<TabKey>('overview');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [darkMode, setDarkMode] = useState(false);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [globalQuery, setGlobalQuery] = useState('');

  // Data state (unchanged pipelines)
  const [supplier, setSupplier] = useState<SupplierProfile | null>(null);
  const [metrics, setMetrics] = useState<SupplierDashboardMetrics | null>(null);
  const [products, setProducts] = useState<SupplierProduct[]>([]);
  const [productsTotal, setProductsTotal] = useState(0);
  const [prodPage, setProdPage] = useState(1);
  const [prodSearch, setProdSearch] = useState('');
  const [prodCatFilter, setProdCatFilter] = useState('all');
  const [prodStatusFilter, setProdStatusFilter] = useState('all');

  const [incomingOrders, setIncomingOrders] = useState<SupplierOrderAssignment[]>([]);
  const [deliveries, setDeliveries] = useState<SupplierDeliveryGroup[]>([]);
  const [settlements, setSettlements] = useState<SupplierSettlementsResponse | null>(null);
  const [supplierPools, setSupplierPools] = useState<SupplierPool[]>([]);
  const [cancellations, setCancellations] = useState<SupplierCancellation[]>([]);
  const [ledgerOk, setLedgerOk] = useState<{ ok: boolean; broken_at: number | null } | null>(null);

  // Order history filters
  const [historyOrders, setHistoryOrders] = useState<SupplierOrderAssignment[]>([]);
  const [histStatus, setHistStatus] = useState('ALL');
  const [histProduct, setHistProduct] = useState('');
  const [histVillage, setHistVillage] = useState('');
  const [histDateFrom, setHistDateFrom] = useState('');
  const [histDateTo, setHistDateTo] = useState('');

  // OTP inputs per delivery_id
  const [otpInputs, setOtpInputs] = useState<Record<string, string>>({});

  // Product editor modal
  const [editingProduct, setEditingProduct] = useState<SupplierProduct | null>(null);
  const [showProductModal, setShowProductModal] = useState(false);
  const [pName, setPName] = useState('');
  const [pBrand, setPBrand] = useState('');
  const [pCategory, setPCategory] = useState('Milk and dairy');
  const [pUnit, setPUnit] = useState('litre');
  const [pDesc, setPDesc] = useState('');
  const [pImage, setPImage] = useState('');
  const [pStock, setPStock] = useState('100');
  const [pMinQty, setPMinQty] = useState('1');
  const [pMaxQty, setPMaxQty] = useState('5000');
  const [pDeliveryFee, setPDeliveryFee] = useState('0');
  const [pDeliveryAvail, setPDeliveryAvail] = useState(true);
  const [pVillages, setPVillages] = useState('Chinnapura, Hosahalli, Kodigehalli');
  const [pTiers, setPTiers] = useState<SupplierPriceTier[]>([
    { min_qty: 1, max_qty: 49, price_per_unit: 55 },
    { min_qty: 50, max_qty: 99, price_per_unit: 50 },
    { min_qty: 100, max_qty: null, price_per_unit: 46 },
  ]);

  // Ask Babaji supplier companion drawer
  const [babajiOpen, setBabajiOpen] = useState(false);
  const [chatInput, setChatInput] = useState('');
  const [babajiMessages, setBabajiMessages] = useState<BabajiChatMsg[]>([
    {
      id: 1,
      sender: 'babaji',
      text: 'Namaste! I am Babaji, your Supplier Companion. Add your wholesale products and bulk pricing tiers to match Kolar village collective pools automatically.',
      time: 'Now',
    },
  ]);

  const loadAll = useCallback(async () => {
    setError(null);
    setRefreshing(true);
    try {
      const [dash, prodRes, ordRes, delRes, setRes, poolsRes, cancelRes] = await Promise.all([
        fetchSupplierDashboard(),
        fetchSupplierProducts({
          q: prodSearch || undefined,
          category: prodCatFilter !== 'all' ? prodCatFilter : undefined,
          status: prodStatusFilter !== 'all' ? prodStatusFilter : undefined,
          page: prodPage,
          page_size: 12,
        }),
        fetchSupplierOrders({ status: 'PENDING_ACCEPTANCE' }),
        fetchSupplierDeliveries(),
        fetchSupplierSettlements(),
        fetchSupplierPools(),
        fetchSupplierCancellations(),
      ]);
      setSupplier(dash.supplier);
      setMetrics(dash.metrics);
      setProducts(prodRes.items);
      setProductsTotal(prodRes.total);
      setIncomingOrders(ordRes.orders);
      setDeliveries(delRes.deliveries);
      setSettlements(setRes);
      setSupplierPools(poolsRes.pools);
      setCancellations(cancelRes.cancellations);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load supplier dashboard');
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [prodCatFilter, prodPage, prodSearch, prodStatusFilter]);

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetchSupplierOrders({
        status: histStatus !== 'ALL' ? histStatus : undefined,
        product: histProduct || undefined,
        village: histVillage || undefined,
        date_from: histDateFrom || undefined,
        date_to: histDateTo || undefined,
      });
      setHistoryOrders(res.orders);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load order history');
    }
  }, [histDateFrom, histDateTo, histProduct, histStatus, histVillage]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useRealtime({
    enabled: Boolean(supplier),
    poolIds: supplierPools.map((p) => p.id),
    onPoolUpdate: () => {
      void loadAll();
    },
  });

  useEffect(() => {
    if (tab === 'history') {
      void loadHistory();
    }
  }, [tab, loadHistory]);

  const openNewProductModal = () => {
    setEditingProduct(null);
    setPName('');
    setPBrand('');
    setPCategory('Milk and dairy');
    setPUnit('litre');
    setPDesc('');
    setPImage('');
    setPStock('100');
    setPMinQty('1');
    setPMaxQty('5000');
    setPDeliveryFee('0');
    setPDeliveryAvail(true);
    setPVillages((supplier?.available_delivery_locations ?? ['Chinnapura', 'Hosahalli', 'Kodigehalli']).join(', '));
    setPTiers([
      { min_qty: 1, max_qty: 49, price_per_unit: 55 },
      { min_qty: 50, max_qty: 99, price_per_unit: 50 },
      { min_qty: 100, max_qty: null, price_per_unit: 46 },
    ]);
    setShowProductModal(true);
  };

  const openEditProductModal = (p: SupplierProduct) => {
    setEditingProduct(p);
    setPName(p.name);
    setPBrand(p.brand);
    setPCategory(p.category);
    setPUnit(p.unit);
    setPDesc(p.description ?? '');
    setPImage(p.images[0] ?? '');
    setPStock(String(p.available_stock));
    setPMinQty(String(p.min_order_qty));
    setPMaxQty(String(p.max_supply_qty));
    setPDeliveryFee(String(p.delivery_fee));
    setPDeliveryAvail(p.delivery_available);
    setPVillages((p.serviceable_villages ?? []).join(', '));
    setPTiers(p.pricing_tiers.length > 0 ? p.pricing_tiers : [{ min_qty: 1, max_qty: null, price_per_unit: 50 }]);
    setShowProductModal(true);
  };

  const handleSaveProduct = async () => {
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      const payload = {
        name: pName.trim(),
        brand: pBrand.trim() || 'Standard',
        category: pCategory,
        unit: pUnit,
        description: pDesc.trim() || undefined,
        images: pImage.trim() ? [pImage.trim()] : [],
        available_stock: Number(pStock) || 0,
        min_order_qty: Number(pMinQty) || 1,
        max_supply_qty: Number(pMaxQty) || 5000,
        delivery_available: pDeliveryAvail,
        delivery_fee: Number(pDeliveryFee) || 0,
        serviceable_clusters: supplier?.serviceable_clusters ?? [1, 2],
        serviceable_villages: pVillages.split(',').map((s) => s.trim()).filter(Boolean),
        pricing_tiers: pTiers.map((tier) => ({
          min_qty: Number(tier.min_qty),
          max_qty: tier.max_qty ? Number(tier.max_qty) : null,
          price_per_unit: Number(tier.price_per_unit),
        })),
        is_active: true,
        out_of_stock: (Number(pStock) || 0) <= 0,
      };
      if (editingProduct) {
        await updateSupplierProduct(editingProduct.id, payload);
        setNotice(`Updated '${payload.name}' in your catalogue.`);
      } else {
        await createSupplierProduct(payload);
        setNotice(`Added '${payload.name}' to your catalogue.`);
      }
      setShowProductModal(false);
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save product');
    } finally {
      setBusy(false);
    }
  };

  const handleToggleProductActive = async (p: SupplierProduct) => {
    setBusy(true);
    setError(null);
    try {
      await updateSupplierProduct(p.id, { is_active: !p.is_active });
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to update status');
    } finally {
      setBusy(false);
    }
  };

  const handleToggleOutOfStock = async (p: SupplierProduct) => {
    setBusy(true);
    setError(null);
    try {
      await updateSupplierProduct(p.id, { out_of_stock: !p.out_of_stock });
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to update stock flag');
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteProduct = async (p: SupplierProduct) => {
    setBusy(true);
    setError(null);
    try {
      await deleteSupplierProduct(p.id);
      setNotice(`Deleted '${p.name}' from catalogue.`);
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Cannot delete product');
    } finally {
      setBusy(false);
    }
  };

  const handleAcceptOrder = async (a: SupplierOrderAssignment) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await acceptSupplierOrder(a.id);
      setNotice(`Accepted Pool #${a.pool_id} (${a.total_qty} ${a.unit} ${a.product_name}). Delivery is now active.`);
      await loadAll();
      setTab('deliveries');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to accept order');
    } finally {
      setBusy(false);
    }
  };

  const handleRejectOrder = async (a: SupplierOrderAssignment) => {
    const reason = window.prompt('Reason for declining this fulfilment request:', 'Insufficient capacity for delivery window');
    if (!reason) return;
    setBusy(true);
    setError(null);
    try {
      await rejectSupplierOrder(a.id, reason);
      setNotice(`Declined Pool #${a.pool_id}. System will match the next eligible supplier.`);
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to reject order');
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyOtp = async (deliveryId: string | number) => {
    const code = (otpInputs[String(deliveryId)] || '').trim();
    if (!code) {
      setError('Enter the household pickup OTP');
      return;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const res = await verifyDeliveryPickupOtp(deliveryId, code);
      setNotice(
        res.pool_progress.all_delivered
          ? `OTP verified! All ${res.pool_progress.total} households collected. 70% payout (₹${res.released_70_amount}) released.`
          : `OTP verified! Progress: ${res.pool_progress.delivered}/${res.pool_progress.total} households.`
      );
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'OTP verification failed');
    } finally {
      setBusy(false);
    }
  };

  const handleReleaseFinal = async (assignmentId: string | number) => {
    setBusy(true);
    setError(null);
    try {
      const res = await releaseFinalSettlement(assignmentId);
      setNotice(`Final 30% (₹${res.released_30_amount}) released. Total settled: ₹${res.total_released}.`);
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to release final settlement');
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyLedger = async () => {
    try {
      const res = await verifyLedgerIntegrity();
      setLedgerOk(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Ledger check failed');
    }
  };

  const handleLogout = async () => {
    await logoutSession();
    onNavigate('/login');
  };

  const verStatus = supplier?.verification_status ?? 'PENDING';

  const handleSendBabaji = (customText?: string) => {
    const query = (customText ?? chatInput).trim();
    if (!query) return;
    const nowLabel = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setBabajiMessages((prev) => [...prev, { id: Date.now(), sender: 'user', text: query, time: nowLabel }]);
    if (!customText) setChatInput('');

    const lower = query.toLowerCase();
    let reply =
      `You have ${products.length} SKU(s) in your catalogue and ${supplierPools.length} active village pool(s). Set competitive volume tiers so village demand matches automatically.`;
    if (lower.includes('pool')) {
      reply =
        supplierPools.length > 0
          ? `There are ${supplierPools.length} pool(s) on your desk right now (${supplierPools
            .slice(0, 3)
            .map((p) => `${p.village}: ${p.product} (${p.total_qty} ${p.unit})`)
            .join(', ')}). Open Village Pools to manage or confirm them.`
          : 'You have no pools yet. Open Village Pools to launch a new collective pool from your catalogue.';
    } else if (lower.includes('status') || lower.includes('pending') || lower.includes('verify')) {
      reply =
        verStatus === 'VERIFIED'
          ? 'Your supplier account is VERIFIED by the SHG/Village Captain network. Live pools and incoming orders are active!'
          : `Your supplier status is ${verStatus}. Set up your catalogue products and quantity tiers now while an SHG/Village Captain reviews your profile.`;
    } else if (lower.includes('add') || lower.includes('product') || lower.includes('catalogue')) {
      reply = 'Opening the Catalogue Product Editor for you now. Set clear quantity tiers to win bulk village orders!';
      openNewProductModal();
    } else if (lower.includes('order')) {
      reply = `You currently have ${incomingOrders.length} pending fulfilment request(s) and ${deliveries.length} active delivery group(s).`;
    }

    setBabajiMessages((prev) => [
      ...prev,
      { id: Date.now() + 1, sender: 'babaji', text: reply, time: nowLabel },
    ]);
  };

  const handleGlobalSearch = (val: string) => {
    setGlobalQuery(val);
    setProdSearch(val);
    setProdPage(1);
  };

  if (loading) {
    return <HalliSantheLoader subtitle="LOADING SUPPLIER PORTAL" />;
  }

  const navGroups: Array<{
    label: string;
    items: Array<{ key: TabKey; label: string; icon: typeof LayoutDashboard; badge?: number }>;
  }> = [
      {
        label: 'Operations',
        items: [
          { key: 'overview', label: 'Overview', icon: LayoutDashboard },
          { key: 'pools', label: 'Village Pools', icon: Layers, badge: supplierPools.length },
          { key: 'forecast', label: 'Demand Forecast', icon: Sparkles },
          { key: 'catalogue', label: 'My Catalogue', icon: Package, badge: metrics?.total_products ?? products.length },
          { key: 'orders', label: 'Incoming Orders', icon: ClipboardList, badge: incomingOrders.length },
          { key: 'deliveries', label: 'Active Deliveries', icon: Truck, badge: deliveries.length },
        ],
      },
      {
        label: 'Finance & Records',
        items: [
          { key: 'settlements', label: 'Earnings & Settlements', icon: IndianRupee },
          { key: 'history', label: 'Order History', icon: History },
        ],
      },
    ];

  const activeNavLabel = navGroups.flatMap((g) => g.items).find((i) => i.key === tab)?.label ?? 'Overview';

  const kpiCards = [
    {
      title: 'Total Products Listed',
      value: metrics?.total_products ?? products.length,
      sub: (metrics?.total_products ?? products.length) > 0 ? 'Synced to Kolar catalogue' : 'Add your first SKU',
      icon: Package,
      accent: 'emerald',
    },
    {
      title: 'Active Products',
      value: metrics?.active_products ?? products.filter((p) => p.is_active && !p.out_of_stock).length,
      sub: 'Live tier pricing enabled',
      icon: CheckCircle2,
      accent: 'teal',
    },
    {
      title: 'Pending Fulfilment',
      value: metrics?.pending_fulfilment_requests ?? incomingOrders.length,
      sub: incomingOrders.length > 0 ? 'Requires supplier acceptance' : 'Awaiting pool lock-in',
      icon: Clock,
      accent: 'amber',
    },
    {
      title: 'Active Deliveries',
      value: metrics?.active_deliveries ?? deliveries.length,
      sub: deliveries.length > 0 ? 'OTP handover in progress' : 'No trucks in transit',
      icon: Truck,
      accent: 'sky',
    },
    {
      title: 'Completed Orders',
      value: metrics?.completed_orders ?? 0,
      sub: 'Fulfilled collective pools',
      icon: ClipboardList,
      accent: 'indigo',
    },
    {
      title: 'Total Earnings',
      value: `₹${(metrics?.total_earnings ?? 0).toLocaleString('en-IN')}`,
      sub: 'Direct bank NEFT/UPI',
      icon: IndianRupee,
      accent: 'emerald',
    },
    {
      title: 'Pending Settlements',
      value: `₹${(metrics?.pending_settlements ?? 0).toLocaleString('en-IN')}`,
      sub: '70% arrival · 30% final',
      icon: FileText,
      accent: 'orange',
    },
    {
      title: 'Supplier Rating',
      value: `${(metrics?.rating ?? 4.0).toFixed(1)} ★`,
      sub: `${metrics?.reliability_score ?? 100}% reliability score`,
      icon: Star,
      accent: 'amber',
    },
  ];

  const statusPillClass =
    verStatus === 'VERIFIED' ? 'verified' : verStatus === 'PENDING' ? 'pending' : 'rejected';

  const filteredPoolsPreview = globalQuery.trim()
    ? supplierPools.filter((p) =>
      `${p.product} ${p.brand} ${p.village}`.toLowerCase().includes(globalQuery.trim().toLowerCase())
    )
    : supplierPools;

  return (
    <div className="sp-shell" data-theme={darkMode ? 'dark' : 'light'}>
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && <div className="sp-backdrop" onClick={() => setSidebarOpen(false)} aria-hidden="true" />}

      {/* DEDICATED LEFT SIDEBAR */}
      <aside className={`sp-sidebar ${sidebarOpen ? 'open' : ''}`} aria-label="Supplier navigation">
        <div className="sp-sidebar-scroll">
          <div className="sp-brand-row">
            <button type="button" className="sp-brand-btn" onClick={() => onNavigate('/')}>
              <div className="sp-brand-icon">
                <BrandLogo size={40} />
              </div>
              <div>
                <span className="sp-brand-name">{t.brandTitle}</span>
                <span className="sp-brand-pill">Supplier Portal</span>
              </div>
            </button>
            <button
              type="button"
              className="sp-close-mobile"
              onClick={() => setSidebarOpen(false)}
              aria-label="Close menu"
            >
              <X size={20} />
            </button>
          </div>

          <nav className="sp-nav">
            {navGroups.map((group) => (
              <div key={group.label}>
                <p className="sp-nav-group-label">{group.label}</p>
                <div className="sp-nav-items">
                  {group.items.map((item) => {
                    const Icon = item.icon;
                    const active = tab === item.key;
                    return (
                      <button
                        key={item.key}
                        type="button"
                        className={`sp-nav-item ${active ? 'active' : ''}`}
                        onClick={() => {
                          setTab(item.key);
                          setSidebarOpen(false);
                        }}
                      >
                        <span className="sp-nav-item-left">
                          <Icon size={16} style={{ color: active ? '#fbbf24' : 'rgba(167, 243, 208, 0.72)' }} />
                          <span>{item.label}</span>
                        </span>
                        {typeof item.badge === 'number' && <span className="sp-nav-badge">{item.badge}</span>}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </nav>
        </div>
      </aside>

      {/* MAIN CONTENT SHELL */}
      <div className="sp-main">
        <header className="sp-topbar">
          <div className="sp-topbar-left">
            <button
              type="button"
              className="sp-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={18} />
            </button>
            <div className="sp-breadcrumb">
              <span className="sp-breadcrumb-muted">{t.brandTitle}</span>
              <ChevronRight size={14} className="sp-breadcrumb-muted" />
              <span className="sp-breadcrumb-active">{activeNavLabel}</span>
            </div>
          </div>

          <div className="sp-topbar-right">
            <div className="sp-search-wrap">
              <Search size={15} className="sp-breadcrumb-muted" />
              <input
                type="text"
                className="sp-search-input"
                placeholder="Search pools, SKUs..."
                value={globalQuery}
                onChange={(e) => handleGlobalSearch(e.target.value)}
              />
            </div>

            <button
              type="button"
              className="sp-icon-btn"
              onClick={() => setDarkMode((d) => !d)}
              title="Toggle Daylight / Forest Dark Mode"
              aria-label="Toggle theme"
            >
              {darkMode ? <Sun size={16} color="#fbbf24" /> : <Moon size={16} />}
            </button>

            <select
              aria-label="Language"
              className="sp-lang-select"
              value={lang}
              onChange={(e) => onLangChange(e.target.value as AppLanguage)}
            >
              {LANGUAGE_OPTIONS.map((opt) => (
                <option key={opt.code} value={opt.code}>
                  {opt.nativeName}
                </option>
              ))}
            </select>

            <button
              type="button"
              className="sp-icon-btn"
              onClick={() => {
                if (incomingOrders.length > 0) {
                  setTab('orders');
                } else {
                  setNotice(
                    verStatus === 'VERIFIED'
                      ? 'All supplier alerts reviewed — no pending notifications.'
                      : 'Your verification is pending SHG/Village Captain review.'
                  );
                }
              }}
              aria-label="Notifications"
            >
              <Bell size={16} />
              {(incomingOrders.length > 0 || verStatus !== 'VERIFIED') && <span className="sp-bell-dot" />}
            </button>

            <button type="button" className="sp-icon-btn danger" onClick={() => void handleLogout()}>
              <LogOut size={15} />
              <span>Logout</span>
            </button>
          </div>
        </header>

        <main className="sp-content">
          {/* SUPPLIER IDENTITY & VERIFICATION STATUS CARD */}
          {supplier && (
            <section className="sp-card">
              <div className="sp-identity-top">
                <div>
                  <div className="sp-loc-row">
                    <span className="sp-loc-pill">
                      <MapPin size={13} />
                      {supplier.village_or_town || 'Kolar'}, {supplier.district || 'Karnataka'}
                    </span>
                    <span className="sp-category-text">• {supplier.business_category || 'Wholesale Supplier'}</span>
                  </div>
                  <h1 className="sp-identity-title">{supplier.business_name}</h1>
                  {supplier.owner_name && (
                    <p className="sp-identity-sub">Owner: {supplier.owner_name}</p>
                  )}
                </div>

                <div className="sp-identity-actions">
                  <span className={`sp-status-pill ${statusPillClass}`}>
                    {verStatus === 'VERIFIED' ? (
                      <>
                        <ShieldCheck size={14} />
                        VERIFIED SUPPLIER
                      </>
                    ) : (
                      <>
                        <AlertCircle size={14} />
                        {verStatus === 'PENDING' ? 'PENDING VERIFICATION' : verStatus}
                      </>
                    )}
                  </span>

                  <button
                    type="button"
                    className="sp-btn-secondary sp-btn-sm"
                    onClick={() => void loadAll()}
                    title="Sync verification & pool status"
                  >
                    <RefreshCw size={14} className={refreshing ? 'sp-spin' : ''} />
                    <span>Sync Status</span>
                  </button>
                </div>
              </div>

              <div className="sp-banner">
                {verStatus !== 'VERIFIED' ? (
                  <>
                    <p>
                      Your supplier account status is <strong>{verStatus}</strong>. You can set up your product
                      catalogue and quantity pricing tiers now, and an <strong>SHG/Village Captain verifier</strong>{' '}
                      will approve your account before live orders are assigned.
                    </p>
                    <button type="button" className="sp-btn-primary sp-btn-sm" onClick={openNewProductModal}>
                      <Plus size={14} />
                      Setup Catalogue Now
                    </button>
                  </>
                ) : (
                  <p>
                    Your supplier account is <strong>VERIFIED</strong> by the SHG/Village Captain network. Your
                    catalogue pricing tiers are active for village collective pool matching and direct fulfilment.
                  </p>
                )}
              </div>
            </section>
          )}

          {error && <div className="hs-alert hs-alert-error">{error}</div>}
          {notice && (
            <div className="hs-alert hs-alert-info" style={{ background: '#dcfce7', color: '#166534' }}>
              {notice}
            </div>
          )}

          {/* A. OVERVIEW */}
          {tab === 'overview' && (
            <>
              {/* 8-CARD KPI BENTO GRID */}
              <section className="sp-kpi-grid">
                {kpiCards.map((kpi) => {
                  const Icon = kpi.icon;
                  return (
                    <div key={kpi.title} className="sp-kpi-card">
                      <div className="sp-kpi-head">
                        <span className="sp-kpi-label">{kpi.title}</span>
                        <div className={`sp-kpi-icon ${kpi.accent}`}>
                          <Icon size={16} />
                        </div>
                      </div>
                      <div>
                        <div className="sp-kpi-value">{kpi.value}</div>
                        <p className="sp-kpi-sub">{kpi.sub}</p>
                      </div>
                    </div>
                  );
                })}
              </section>

              {/* BOTTOM WORKSPACE: QUICK ACTIONS + ACTIVE VILLAGE POOLS PREVIEW */}
              <section className="sp-overview-grid">
                <div className="sp-card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
                  <div>
                    <div className="sp-panel-head">
                      <h2 className="sp-panel-title">Quick Actions</h2>
                      <span className="sp-step-pill">
                        Onboarding Step {products.length > 0 && verStatus === 'VERIFIED' ? '2/2' : products.length > 0 ? '2/2' : '1/2'}
                      </span>
                    </div>
                    <p style={{ fontSize: '0.85rem', color: 'var(--sp-text-secondary)', margin: 0, lineHeight: 1.5 }}>
                      Configure predefined quantity pricing tiers so village pools automatically match to your wholesale
                      catalogue.
                    </p>

                    <div className="sp-checklist">
                      <div className="sp-check-row">
                        <span className="sp-check-left">
                          <CheckCircle2 size={16} color={products.length > 0 ? '#059669' : '#94a3b8'} />
                          <span>Add wholesale products & bulk slabs</span>
                        </span>
                        <span>{products.length} added</span>
                      </div>
                      <div className="sp-check-row">
                        <span className="sp-check-left">
                          <CheckCircle2 size={16} color={verStatus === 'VERIFIED' ? '#059669' : '#d97706'} />
                          <span>SHG Village Captain Verification</span>
                        </span>
                        <span>{verStatus}</span>
                      </div>
                    </div>
                  </div>

                  <div className="sp-quick-actions-foot">
                    <button type="button" className="sp-btn-primary" style={{ flex: 1 }} onClick={openNewProductModal}>
                      <Plus size={16} />
                      Add Catalogue Product
                    </button>
                    <button type="button" className="sp-btn-secondary" onClick={() => setTab('orders')}>
                      Review Incoming Orders
                    </button>
                  </div>
                </div>

                <div className="sp-card">
                  <div className="sp-panel-head">
                    <div>
                      <h2 className="sp-panel-title">Active Village Pools</h2>
                      <p style={{ fontSize: '0.76rem', color: 'var(--sp-text-muted)', margin: '2px 0 0' }}>
                        Live collective demand aggregating across nearby panchayats
                      </p>
                    </div>
                    <button type="button" className="sp-link-btn" onClick={() => setTab('pools')}>
                      <span>View All Pools</span>
                      <ArrowUpRight size={14} />
                    </button>
                  </div>

                  {filteredPoolsPreview.length === 0 ? (
                    <div className="sp-empty-state" style={{ margin: '18px auto 6px', padding: '28px 18px' }}>
                      <p style={{ margin: '0 0 12px', fontSize: '0.84rem', color: 'var(--sp-text-secondary)' }}>
                        No active village pools matched yet. Launch or manage collective pools directly from the Village
                        Pools tab.
                      </p>
                      <button type="button" className="sp-btn-primary sp-btn-sm" onClick={() => setTab('pools')}>
                        Open Village Pools
                      </button>
                    </div>
                  ) : (
                    <div className="sp-pool-preview-list">
                      {filteredPoolsPreview.slice(0, 4).map((pool) => (
                        <div key={String(pool.id)} className="sp-pool-preview-item">
                          <div>
                            <div className="sp-pool-tags">
                              <span className="sp-village-tag">{pool.village}</span>
                              <span style={{ fontSize: '0.72rem', fontWeight: 600, color: '#d97706' }}>
                                {pool.state}
                              </span>
                            </div>
                            <div style={{ fontWeight: 700, fontSize: '0.92rem' }}>
                              {pool.product} ({pool.brand})
                            </div>
                            <div style={{ fontSize: '0.76rem', color: 'var(--sp-text-muted)', marginTop: 2 }}>
                              {pool.households} families pooled · Current rate ₹{pool.current_unit_price}/{pool.unit}
                            </div>
                          </div>

                          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                            <div style={{ textAlign: 'right' }}>
                              <div style={{ fontWeight: 800, fontSize: '0.98rem' }}>
                                {pool.total_qty} {pool.unit}
                              </div>
                              <div style={{ fontSize: '0.7rem', color: 'var(--sp-text-muted)' }}>
                                MOQ {pool.minimum_quantity} {pool.unit}
                              </div>
                            </div>
                            <button
                              type="button"
                              className="sp-btn-primary sp-btn-sm"
                              onClick={() => setTab('pools')}
                            >
                              Manage Pool
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </section>
            </>
          )}

          {/* B. POOLS */}
          {tab === 'pools' && (
            <section className="sp-card">
              <SupplierPoolsTab
                pools={supplierPools}
                cancellations={cancellations}
                products={products}
                isVerified={verStatus === 'VERIFIED'}
                onRefresh={loadAll}
                onNotice={setNotice}
                onError={setError}
              />
            </section>
          )}

          {/* B2. ML DEMAND FORECAST */}
          {tab === 'forecast' && (
            <section className="sp-card">
              <SupplierForecastTab />
            </section>
          )}

          {/* C. MY CATALOGUE */}
          {tab === 'catalogue' && (
            <section className="sp-card">
              <div className="sp-toolbar">
                <div className="sp-filter-row">
                  <input
                    className="sp-input"
                    style={{ minWidth: 200 }}
                    placeholder="Search product or brand..."
                    value={prodSearch}
                    onChange={(e) => {
                      setProdSearch(e.target.value);
                      setProdPage(1);
                    }}
                  />
                  <select
                    className="sp-select"
                    value={prodCatFilter}
                    onChange={(e) => {
                      setProdCatFilter(e.target.value);
                      setProdPage(1);
                    }}
                  >
                    <option value="all">All Categories</option>
                    {CATEGORY_OPTIONS.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <select
                    className="sp-select"
                    value={prodStatusFilter}
                    onChange={(e) => {
                      setProdStatusFilter(e.target.value);
                      setProdPage(1);
                    }}
                  >
                    <option value="all">All Statuses</option>
                    <option value="active">Active & In Stock</option>
                    <option value="inactive">Disabled</option>
                    <option value="out_of_stock">Out of Stock</option>
                  </select>
                </div>
                <button type="button" className="sp-btn-primary" onClick={openNewProductModal}>
                  <Plus size={15} />
                  Add Product
                </button>
              </div>

              {products.length === 0 ? (
                <div className="sp-empty-state">
                  <div className="sp-empty-icon">
                    <Package size={24} />
                  </div>
                  <h3 style={{ margin: '0 0 6px', fontSize: '1rem' }}>No products listed yet</h3>
                  <p style={{ margin: '0 0 18px', fontSize: '0.82rem', color: 'var(--sp-text-secondary)' }}>
                    Add staple commodities like Sona Masoori Rice, Ragi, or Sunflower Oil with volume discounts so
                    village captains can approve your catalogue.
                  </p>
                  <button type="button" className="sp-btn-primary sp-btn-sm" onClick={openNewProductModal}>
                    <Plus size={14} />
                    Create First Product Tier
                  </button>
                </div>
              ) : (
                <div className="sp-catalogue-grid">
                  {products.map((p) => (
                    <div key={String(p.id)} className="sp-sku-card">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
                        <div>
                          <h3 style={{ margin: 0, fontSize: '1rem', fontWeight: 700 }}>{p.name}</h3>
                          <div style={{ fontSize: '0.76rem', color: 'var(--sp-text-muted)', marginTop: 2 }}>
                            {p.brand} · {p.category} · Unit: <strong>{p.unit}</strong>
                          </div>
                        </div>
                        <span
                          className="hs-badge"
                          style={{
                            background: !p.is_active ? '#f1f5f9' : p.out_of_stock ? '#fee2e2' : '#dcfce7',
                            color: !p.is_active ? '#475569' : p.out_of_stock ? '#b91c1c' : '#15803d',
                          }}
                        >
                          {!p.is_active ? 'Disabled' : p.out_of_stock ? 'Out of Stock' : 'Active'}
                        </span>
                      </div>

                      <div
                        style={{
                          fontSize: '0.8rem',
                          display: 'flex',
                          justifyContent: 'space-between',
                          background: 'var(--sp-surface)',
                          border: '1px solid var(--sp-border)',
                          padding: '8px 10px',
                          borderRadius: 10,
                        }}
                      >
                        <span>
                          Available Stock: <strong>{p.available_stock} {p.unit}</strong>
                        </span>
                        <span>
                          Min Order: <strong>{p.min_order_qty} {p.unit}</strong>
                        </span>
                      </div>

                      {p.has_active_orders && (
                        <div style={{ fontSize: '0.76rem', color: '#0369a1', fontWeight: 600 }}>
                          Currently linked to active pool orders
                        </div>
                      )}

                      <div>
                        <div style={{ fontSize: '0.76rem', fontWeight: 700, marginBottom: 6, color: 'var(--sp-text-secondary)' }}>
                          Quantity Pricing Tiers:
                        </div>
                        <div style={{ display: 'grid', gap: 5 }}>
                          {p.pricing_tiers.map((tier, i) => (
                            <div key={i} className="sp-tier-row">
                              <span>
                                {tier.max_qty ? `${tier.min_qty}–${tier.max_qty} ${p.unit}` : `${tier.min_qty}+ ${p.unit}`}
                              </span>
                              <strong>₹{tier.price_per_unit}/{p.unit}</strong>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 'auto', paddingTop: 4 }}>
                        <button type="button" className="sp-btn-secondary sp-btn-sm" onClick={() => openEditProductModal(p)}>
                          <Edit3 size={13} /> Edit
                        </button>
                        <button
                          type="button"
                          className="sp-btn-secondary sp-btn-sm"
                          disabled={busy}
                          onClick={() => void handleToggleProductActive(p)}
                        >
                          {p.is_active ? 'Disable' : 'Enable'}
                        </button>
                        <button
                          type="button"
                          className="sp-btn-secondary sp-btn-sm"
                          disabled={busy}
                          onClick={() => void handleToggleOutOfStock(p)}
                        >
                          {p.out_of_stock ? 'Mark In Stock' : 'Out of Stock'}
                        </button>
                        <button
                          type="button"
                          className="sp-btn-secondary sp-btn-sm"
                          disabled={busy || Boolean(p.has_active_orders)}
                          title={p.has_active_orders ? 'Cannot delete product with active orders' : 'Delete product'}
                          onClick={() => void handleDeleteProduct(p)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {productsTotal > 12 && (
                <div style={{ display: 'flex', justifyContent: 'center', gap: 10, marginTop: 16 }}>
                  <button
                    type="button"
                    className="sp-btn-secondary sp-btn-sm"
                    disabled={prodPage <= 1}
                    onClick={() => setProdPage((p) => p - 1)}
                  >
                    Previous
                  </button>
                  <span style={{ alignSelf: 'center', fontSize: 13 }}>Page {prodPage}</span>
                  <button
                    type="button"
                    className="sp-btn-secondary sp-btn-sm"
                    disabled={prodPage * 12 >= productsTotal}
                    onClick={() => setProdPage((p) => p + 1)}
                  >
                    Next
                  </button>
                </div>
              )}
            </section>
          )}

          {/* D. INCOMING ORDERS */}
          {tab === 'orders' && (
            <section className="sp-card">
              <div className="sp-panel-head" style={{ marginBottom: 14 }}>
                <h2 className="sp-panel-title">Incoming Orders</h2>
              </div>
              {incomingOrders.length === 0 ? (
                <div className="sp-empty-state">
                  <p style={{ margin: '0 0 14px', color: 'var(--sp-text-secondary)', fontSize: '0.86rem' }}>
                    No pending fulfilment requests right now. When a village pool closes and matches your catalogue, it
                    will appear here.
                  </p>
                  <button type="button" className="sp-btn-primary sp-btn-sm" onClick={() => setTab('overview')}>
                    Back to Overview
                  </button>
                </div>
              ) : (
                <div style={{ display: 'grid', gap: 12 }}>
                  {incomingOrders.map((o) => (
                    <div
                      key={String(o.id)}
                      className="sp-subtle-card"
                      style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 14, alignItems: 'center' }}
                    >
                      <div>
                        <div style={{ fontSize: 12, color: 'var(--sp-text-muted)' }}>
                          Pool #{o.pool_id} · {o.village}
                        </div>
                        <h3 style={{ margin: '2px 0', fontSize: 17 }}>
                          {o.product_name} ({o.brand})
                        </h3>
                        <div style={{ fontSize: 13, color: 'var(--sp-text-secondary)', marginTop: 4 }}>
                          Quantity: <strong>{o.total_qty} {o.unit}</strong> ({o.household_count} households) · Agreed Rate:{' '}
                          <strong>₹{o.unit_price}/{o.unit}</strong>
                          {o.delivery_fee > 0 ? ` + ₹${o.delivery_fee} delivery` : ''}
                        </div>
                        <div style={{ fontSize: 13, marginTop: 4 }}>
                          Total Order Value:{' '}
                          <strong style={{ color: '#15803d' }}>₹{o.total_amount.toLocaleString('en-IN')}</strong> · Your
                          Stock: <strong>{o.current_available_stock} {o.unit}</strong>
                        </div>
                        {!o.can_accept && (
                          <div style={{ fontSize: 12, color: '#b91c1c', marginTop: 4 }}>
                            Insufficient available stock ({o.current_available_stock} &lt; {o.total_qty} {o.unit}). Update
                            stock or decline.
                          </div>
                        )}
                      </div>
                      <div style={{ display: 'flex', gap: 8 }}>
                        <button
                          type="button"
                          className="sp-btn-primary sp-btn-sm"
                          disabled={busy || !o.can_accept}
                          onClick={() => void handleAcceptOrder(o)}
                        >
                          <CheckCircle2 size={14} />
                          Accept & Fulfil
                        </button>
                        <button
                          type="button"
                          className="sp-btn-secondary sp-btn-sm"
                          disabled={busy}
                          onClick={() => void handleRejectOrder(o)}
                        >
                          <XCircle size={14} />
                          Reject
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* E. ACTIVE DELIVERIES */}
          {tab === 'deliveries' && (
            <section className="sp-card">
              <div className="sp-panel-head" style={{ marginBottom: 14 }}>
                <h2 className="sp-panel-title">Active Deliveries</h2>
              </div>
              {deliveries.length === 0 ? (
                <div className="sp-empty-state">
                  <p style={{ margin: '0 0 14px', color: 'var(--sp-text-secondary)', fontSize: '0.86rem' }}>
                    No active deliveries. Accept an incoming order to begin household OTP-verified delivery.
                  </p>
                  <button type="button" className="sp-btn-primary sp-btn-sm" onClick={() => setTab('overview')}>
                    Back to Overview
                  </button>
                </div>
              ) : (
                <div style={{ display: 'grid', gap: 16 }}>
                  {deliveries.map((d) => (
                    <div key={String(d.assignment_id)} className="sp-subtle-card">
                      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
                        <div>
                          <div style={{ fontSize: 12, color: 'var(--sp-text-muted)' }}>
                            Pool #{d.pool_id} · Pickup Village: {d.village}
                          </div>
                          <h3 style={{ margin: '2px 0' }}>
                            {d.product_name} ({d.brand}) — {d.total_qty} {d.unit}
                          </h3>
                        </div>
                        <div style={{ textAlign: 'right' }}>
                          <div style={{ fontSize: 13, fontWeight: 700 }}>
                            {d.collected_count} / {d.total_households} households collected ({d.progress_pct}%)
                          </div>
                          <div style={{ fontSize: 12, color: 'var(--sp-text-muted)' }}>
                            {d.collected_qty} / {d.total_qty} {d.unit} handed over
                          </div>
                        </div>
                      </div>

                      <div style={{ height: 8, background: 'var(--sp-border)', borderRadius: 99, overflow: 'hidden', marginBottom: 14 }}>
                        <div style={{ width: `${d.progress_pct}%`, height: '100%', background: '#16a34a', transition: 'width 0.3s ease' }} />
                      </div>

                      <div className="sp-table-wrap">
                        <table className="sp-table">
                          <thead>
                            <tr>
                              <th>Household / Family</th>
                              <th>Quantity</th>
                              <th>Status</th>
                              <th>OTP Verification</th>
                            </tr>
                          </thead>
                          <tbody>
                            {d.households.map((h) => {
                              const done = h.delivery_status === 'DELIVERED';
                              const did = String(h.delivery_id);
                              return (
                                <tr key={did}>
                                  <td style={{ fontWeight: 600 }}>{h.household_name}</td>
                                  <td>{h.qty} {h.unit}</td>
                                  <td>
                                    <span style={{ color: statusColor(h.delivery_status), fontWeight: 600 }}>
                                      {h.delivery_status}
                                    </span>
                                  </td>
                                  <td>
                                    {done ? (
                                      <span style={{ color: '#15803d', fontWeight: 600 }}>Collected & Verified</span>
                                    ) : (
                                      <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                                        <input
                                          className="sp-input"
                                          style={{ maxWidth: 130, padding: '6px 10px' }}
                                          placeholder="6-digit OTP"
                                          value={otpInputs[did] ?? ''}
                                          onChange={(e) => setOtpInputs((prev) => ({ ...prev, [did]: e.target.value }))}
                                        />
                                        <button
                                          type="button"
                                          className="sp-btn-primary sp-btn-sm"
                                          disabled={busy}
                                          onClick={() => void handleVerifyOtp(h.delivery_id)}
                                        >
                                          Verify OTP
                                        </button>
                                      </div>
                                    )}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* F. EARNINGS & SETTLEMENTS */}
          {tab === 'settlements' && settlements && (
            <section style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14 }}>
                <div className="sp-card">
                  <div style={{ fontSize: 12, color: 'var(--sp-text-muted)' }}>Total Order Value</div>
                  <div style={{ fontSize: 24, fontWeight: 800, marginTop: 6 }}>
                    ₹{settlements.summary.total_order_value.toLocaleString('en-IN')}
                  </div>
                </div>
                <div className="sp-card">
                  <div style={{ fontSize: 12, color: 'var(--sp-text-muted)' }}>Amount Released (70% / 100%)</div>
                  <div style={{ fontSize: 24, fontWeight: 800, color: '#15803d', marginTop: 6 }}>
                    ₹{settlements.summary.amount_released.toLocaleString('en-IN')}
                  </div>
                </div>
                <div className="sp-card">
                  <div style={{ fontSize: 12, color: 'var(--sp-text-muted)' }}>Pending Settlement</div>
                  <div style={{ fontSize: 24, fontWeight: 800, color: '#b45309', marginTop: 6 }}>
                    ₹{settlements.summary.pending_amount.toLocaleString('en-IN')}
                  </div>
                </div>
              </div>

              <div className="sp-card">
                <h3 style={{ marginTop: 0 }}>Order-Wise Settlement Breakdown</h3>
                {settlements.orders.length === 0 ? (
                  <p style={{ color: 'var(--sp-text-muted)', marginBottom: 0 }}>No settled or in-delivery orders yet.</p>
                ) : (
                  <div className="sp-table-wrap">
                    <table className="sp-table">
                      <thead>
                        <tr>
                          <th>Pool</th>
                          <th>Product</th>
                          <th>Qty</th>
                          <th>Total</th>
                          <th>Released</th>
                          <th>Pending</th>
                          <th>Status</th>
                          <th>Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {settlements.orders.map((row) => (
                          <tr key={String(row.assignment_id)}>
                            <td>#{row.pool_id}</td>
                            <td>{row.product_name} ({row.brand})</td>
                            <td>{row.total_qty} {row.unit}</td>
                            <td>₹{row.total_amount}</td>
                            <td style={{ color: '#15803d', fontWeight: 600 }}>₹{row.released_amount}</td>
                            <td style={{ color: '#b45309' }}>₹{row.pending_amount}</td>
                            <td>{row.settlement_status}</td>
                            <td>
                              {row.settlement_status === 'PARTIAL_70' ? (
                                <button
                                  type="button"
                                  className="sp-btn-primary sp-btn-sm"
                                  disabled={busy}
                                  onClick={() => void handleReleaseFinal(row.assignment_id)}
                                >
                                  Release Final 30%
                                </button>
                              ) : (
                                <span style={{ fontSize: 12, color: 'var(--sp-text-muted)' }}>
                                  {row.settlement_status === 'RELEASED_100' ? 'Settled' : 'Awaiting delivery'}
                                </span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="sp-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <h3 style={{ margin: 0 }}>Tamper-Evident Ledger History</h3>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    {ledgerOk && (
                      <span style={{ fontSize: 12, fontWeight: 700, color: ledgerOk.ok ? '#15803d' : '#b91c1c' }}>
                        {ledgerOk.ok ? 'Chain Verified OK' : `Broken at #${ledgerOk.broken_at}`}
                      </span>
                    )}
                    <button type="button" className="sp-btn-secondary sp-btn-sm" onClick={() => void handleVerifyLedger()}>
                      Verify Ledger Integrity
                    </button>
                  </div>
                </div>
                {settlements.transactions.length === 0 ? (
                  <p style={{ color: 'var(--sp-text-muted)', marginBottom: 0 }}>
                    No ledger entries recorded for your supplier account yet.
                  </p>
                ) : (
                  <div style={{ display: 'grid', gap: 6, fontSize: 12 }}>
                    {settlements.transactions.map((tx) => (
                      <div
                        key={tx.seq}
                        className="sp-subtle-card"
                        style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 12px', borderRadius: 8 }}
                      >
                        <span>
                          <strong>#{tx.seq}</strong> · {tx.etype}
                        </span>
                        <span style={{ color: 'var(--sp-text-muted)', fontFamily: 'monospace' }}>
                          {tx.hash.slice(0, 14)}…
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </section>
          )}

          {/* G. ORDER HISTORY */}
          {tab === 'history' && (
            <section className="sp-card">
              <div className="sp-toolbar">
                <div className="sp-filter-row">
                  <select className="sp-select" value={histStatus} onChange={(e) => setHistStatus(e.target.value)}>
                    <option value="ALL">All Statuses</option>
                    <option value="PENDING_ACCEPTANCE">Pending Acceptance</option>
                    <option value="IN_DELIVERY">In Delivery</option>
                    <option value="COMPLETED">Completed</option>
                    <option value="REJECTED">Rejected</option>
                    <option value="CANCELLED">Cancelled</option>
                  </select>
                  <input
                    className="sp-input"
                    style={{ maxWidth: 180 }}
                    placeholder="Filter by product..."
                    value={histProduct}
                    onChange={(e) => setHistProduct(e.target.value)}
                  />
                  <input
                    className="sp-input"
                    style={{ maxWidth: 160 }}
                    placeholder="Filter by village..."
                    value={histVillage}
                    onChange={(e) => setHistVillage(e.target.value)}
                  />
                  <input
                    type="date"
                    className="sp-input"
                    style={{ maxWidth: 150 }}
                    value={histDateFrom}
                    onChange={(e) => setHistDateFrom(e.target.value)}
                  />
                  <input
                    type="date"
                    className="sp-input"
                    style={{ maxWidth: 150 }}
                    value={histDateTo}
                    onChange={(e) => setHistDateTo(e.target.value)}
                  />
                </div>
                <button type="button" className="sp-btn-primary sp-btn-sm" onClick={() => void loadHistory()}>
                  Apply Filters
                </button>
              </div>

              {historyOrders.length === 0 ? (
                <div className="sp-empty-state">
                  <p style={{ color: 'var(--sp-text-muted)', margin: 0 }}>No order history matching your filters.</p>
                </div>
              ) : (
                <div className="sp-table-wrap">
                  <table className="sp-table">
                    <thead>
                      <tr>
                        <th>Pool</th>
                        <th>Product</th>
                        <th>Village</th>
                        <th>Qty</th>
                        <th>Unit Price</th>
                        <th>Total</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {historyOrders.map((o) => (
                        <tr key={String(o.id)}>
                          <td>#{o.pool_id}</td>
                          <td>{o.product_name} ({o.brand})</td>
                          <td>{o.village}</td>
                          <td>{o.total_qty} {o.unit}</td>
                          <td>₹{o.unit_price}/{o.unit}</td>
                          <td>₹{o.total_amount}</td>
                          <td style={{ fontWeight: 600, color: statusColor(o.status) }}>{o.status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}
        </main>
      </div>

      {/* Add / Edit Product + Quantity Pricing Tier Modal */}
      {showProductModal && (
        <div className="sp-modal-backdrop">
          <div className="sp-modal">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, paddingBottom: 12, borderBottom: '1px solid var(--sp-border)' }}>
              <div>
                <h2 style={{ margin: 0, fontSize: '1.15rem' }}>
                  {editingProduct ? 'Edit Catalogue Product' : 'Add Wholesale Catalogue Product'}
                </h2>
                <p style={{ margin: '2px 0 0', fontSize: '0.78rem', color: 'var(--sp-text-muted)' }}>
                  Define stock and bulk quantity discount tiers for automated village pool matching
                </p>
              </div>
              <button
                type="button"
                className="sp-icon-btn"
                onClick={() => setShowProductModal(false)}
                aria-label="Close modal"
              >
                <X size={16} />
              </button>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <div className="hs-field">
                <label className="hs-label">Product Name *</label>
                <input className="hs-input" value={pName} onChange={(e) => setPName(e.target.value)} placeholder="e.g. Amul Milk" />
              </div>
              <div className="hs-field">
                <label className="hs-label">Brand *</label>
                <input className="hs-input" value={pBrand} onChange={(e) => setPBrand(e.target.value)} placeholder="e.g. Amul" />
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <div className="hs-field">
                <label className="hs-label">Category *</label>
                <select className="hs-input" value={pCategory} onChange={(e) => setPCategory(e.target.value)}>
                  {CATEGORY_OPTIONS.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <div className="hs-field">
                <label className="hs-label">Measurement Unit *</label>
                <select className="hs-input" value={pUnit} onChange={(e) => setPUnit(e.target.value)}>
                  {UNIT_OPTIONS.map((u) => <option key={u.value} value={u.value}>{u.label}</option>)}
                </select>
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 10 }}>
              <div className="hs-field">
                <label className="hs-label">Available Stock ({pUnit}) *</label>
                <input type="number" min="0" className="hs-input" value={pStock} onChange={(e) => setPStock(e.target.value)} />
              </div>
              <div className="hs-field">
                <label className="hs-label">Min Order ({pUnit})</label>
                <input type="number" min="1" className="hs-input" value={pMinQty} onChange={(e) => setPMinQty(e.target.value)} />
              </div>
              <div className="hs-field">
                <label className="hs-label">Max Supply ({pUnit})</label>
                <input type="number" min="1" className="hs-input" value={pMaxQty} onChange={(e) => setPMaxQty(e.target.value)} />
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <div className="hs-field">
                <label className="hs-label">Delivery Fee (₹ per pool)</label>
                <input type="number" min="0" className="hs-input" value={pDeliveryFee} onChange={(e) => setPDeliveryFee(e.target.value)} />
              </div>
              <div className="hs-field">
                <label className="hs-label">Delivery Availability</label>
                <select className="hs-input" value={pDeliveryAvail ? 'yes' : 'no'} onChange={(e) => setPDeliveryAvail(e.target.value === 'yes')}>
                  <option value="yes">Delivery Available</option>
                  <option value="no">Pickup Only / Unavailable</option>
                </select>
              </div>
            </div>

            <div className="hs-field">
              <label className="hs-label">Serviceable Villages (comma-separated)</label>
              <input className="hs-input" value={pVillages} onChange={(e) => setPVillages(e.target.value)} />
            </div>

            <div className="hs-field">
              <label className="hs-label">Product Image URL (optional)</label>
              <input className="hs-input" value={pImage} onChange={(e) => setPImage(e.target.value)} placeholder="https://..." />
            </div>

            <div className="hs-field">
              <label className="hs-label">Description</label>
              <input className="hs-input" value={pDesc} onChange={(e) => setPDesc(e.target.value)} placeholder="Short product description" />
            </div>

            <div className="sp-subtle-card" style={{ marginBottom: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <strong style={{ fontSize: '0.84rem' }}>Quantity-Based Pricing Tiers (₹ per {pUnit})</strong>
                <button
                  type="button"
                  className="sp-btn-secondary sp-btn-sm"
                  onClick={() => {
                    const last = pTiers[pTiers.length - 1];
                    const nextMin = last ? (last.max_qty ? last.max_qty + 1 : last.min_qty + 50) : 1;
                    setPTiers([...pTiers, { min_qty: nextMin, max_qty: null, price_per_unit: Math.max(1, (last?.price_per_unit ?? 50) - 5) }]);
                  }}
                >
                  + Add Tier
                </button>
              </div>
              <p style={{ fontSize: 12, color: 'var(--sp-text-muted)', margin: '0 0 10px' }}>
                Set lower prices for larger village pool quantities. Leave "To" blank for open-ended bulk tiers (e.g. 200+ {pUnit}).
              </p>

              <div style={{ display: 'grid', gap: 8 }}>
                {pTiers.map((tier, idx) => (
                  <div key={idx} style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr auto', gap: 8, alignItems: 'center' }}>
                    <div>
                      <span style={{ fontSize: 11, color: 'var(--sp-text-muted)' }}>From ({pUnit})</span>
                      <input
                        type="number"
                        min="1"
                        className="hs-input"
                        value={tier.min_qty}
                        onChange={(e) => {
                          const next = [...pTiers];
                          next[idx] = { ...tier, min_qty: Number(e.target.value) };
                          setPTiers(next);
                        }}
                      />
                    </div>
                    <div>
                      <span style={{ fontSize: 11, color: 'var(--sp-text-muted)' }}>To ({pUnit}, optional)</span>
                      <input
                        type="number"
                        min="1"
                        className="hs-input"
                        placeholder="+"
                        value={tier.max_qty ?? ''}
                        onChange={(e) => {
                          const next = [...pTiers];
                          next[idx] = { ...tier, max_qty: e.target.value ? Number(e.target.value) : null };
                          setPTiers(next);
                        }}
                      />
                    </div>
                    <div>
                      <span style={{ fontSize: 11, color: 'var(--sp-text-muted)' }}>Price ₹/{pUnit}</span>
                      <input
                        type="number"
                        min="1"
                        step="0.01"
                        className="hs-input"
                        value={tier.price_per_unit}
                        onChange={(e) => {
                          const next = [...pTiers];
                          next[idx] = { ...tier, price_per_unit: Number(e.target.value) };
                          setPTiers(next);
                        }}
                      />
                    </div>
                    <button
                      type="button"
                      className="sp-btn-secondary sp-btn-sm"
                      disabled={pTiers.length <= 1}
                      style={{ marginTop: 14 }}
                      onClick={() => setPTiers(pTiers.filter((_, i) => i !== idx))}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
              <button type="button" className="sp-btn-secondary" onClick={() => setShowProductModal(false)}>
                Cancel
              </button>
              <button
                type="button"
                className="sp-btn-primary"
                disabled={busy || !pName.trim() || pTiers.length === 0}
                onClick={() => void handleSaveProduct()}
              >
                {editingProduct ? 'Save Changes' : 'Add to Catalogue'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* RIGHT SLIDE-OVER "ASK BABAJI" SUPPLIER COMPANION DRAWER */}
      {babajiOpen && (
        <div className="sp-drawer-backdrop" onClick={() => setBabajiOpen(false)}>
          <div className="sp-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="sp-drawer-head">
              <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                <div className="sp-babaji-medallion">
                  <div className="sp-babaji-medallion-inner">
                    <Sparkles size={18} color="#fcd34d" />
                  </div>
                </div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.96rem', color: '#ffffff' }}>Ask Babaji</div>
                  <div style={{ fontSize: '0.72rem', color: 'rgba(167, 243, 208, 0.8)' }}>
                    Supplier Voice & Pricing Companion
                  </div>
                </div>
              </div>
              <button
                type="button"
                className="sp-close-mobile"
                style={{ display: 'inline-flex' }}
                onClick={() => setBabajiOpen(false)}
                aria-label="Close Babaji drawer"
              >
                <X size={18} />
              </button>
            </div>

            <div className="sp-drawer-messages">
              {babajiMessages.map((m) => (
                <div key={m.id} className={`sp-msg ${m.sender}`}>
                  <div>{m.text}</div>
                  <div style={{ fontSize: '0.65rem', opacity: 0.65, marginTop: 4 }}>{m.time}</div>
                </div>
              ))}
            </div>

            <div className="sp-drawer-foot">
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {['Check active village pools', 'Why is my status pending?', 'Add a new product'].map((chip) => (
                  <button key={chip} type="button" className="sp-chip-btn" onClick={() => handleSendBabaji(chip)}>
                    {chip}
                  </button>
                ))}
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                <input
                  type="text"
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') handleSendBabaji();
                  }}
                  placeholder="Ask Babaji about pools, tiers..."
                  style={{
                    flex: 1,
                    background: '#183325',
                    border: '1px solid #2b5640',
                    borderRadius: 11,
                    padding: '9px 12px',
                    color: '#ffffff',
                    fontSize: '0.85rem',
                    outline: 'none',
                  }}
                />
                <button
                  type="button"
                  onClick={() => handleSendBabaji()}
                  style={{
                    padding: '9px 12px',
                    borderRadius: 11,
                    border: 'none',
                    background: '#fbbf24',
                    color: '#132a1e',
                    cursor: 'pointer',
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                  aria-label="Send message"
                >
                  <Send size={16} />
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
