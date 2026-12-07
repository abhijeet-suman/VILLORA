import { useCallback, useEffect, useState } from 'react';
import { RefreshCw, Sparkles, TrendingUp } from 'lucide-react';
import { fetchVillages, type VillageRecord } from '../../lib/onboardingApi';
import { fetchVillageForecast, type VillageForecastResponse } from '../../lib/supplierApi';

const FALLBACK_VILLAGES: Array<{ id: string; label: string }> = [
  { id: '1', label: 'Chinnapura (v_01)' },
  { id: '2', label: 'Hosahalli (v_02)' },
  { id: '3', label: 'Kodigehalli (v_03)' },
  { id: 'v_09', label: 'Tekal_Dry (Cold-Start Test)' },
  { id: 'v_10', label: 'Bethamangala_Dairy (Cold-Start Test)' },
];

const MONTH_OPTIONS = [
  '2026-12',
  '2026-11',
  '2026-10',
  '2026-09',
  '2026-06',
  '2026-03',
];

export function SupplierForecastTab() {
  const [villages, setVillages] = useState<Array<{ id: string; label: string }>>(FALLBACK_VILLAGES);
  const [selectedVillage, setSelectedVillage] = useState<string>('1');
  const [yearMonth, setYearMonth] = useState<string>('2026-12');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [forecast, setForecast] = useState<VillageForecastResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchVillages()
      .then((res) => {
        if (cancelled || !res.villages?.length) return;
        const mapped = res.villages.slice(0, 60).map((v: VillageRecord) => ({
          id: String(v.id),
          label: `${v.name}${v.taluk ? ` (${v.taluk})` : ''}`,
        }));
        setVillages([...mapped, ...FALLBACK_VILLAGES.filter((f) => f.id.startsWith('v_'))]);
      })
      .catch(() => {
        // Keep fallback Kolar villages if village list is unavailable
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const loadForecast = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchVillageForecast(selectedVillage, yearMonth);
      setForecast(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load ML demand forecast');
      setForecast(null);
    } finally {
      setLoading(false);
    }
  }, [selectedVillage, yearMonth]);

  useEffect(() => {
    void loadForecast();
  }, [loadForecast]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="sp-toolbar" style={{ flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
            <Sparkles size={18} />
            ML Cold-Start Demand Forecast
          </h3>
          <p className="sp-muted" style={{ margin: '4px 0 0', fontSize: 13 }}>
            Predicted monthly village demand, flexible volume, brand split, and co-load piggyback signals.
          </p>
        </div>

        <div className="sp-filter-row" style={{ gap: 8 }}>
          <select
            className="sp-input"
            aria-label="Select village"
            value={selectedVillage}
            onChange={(e) => setSelectedVillage(e.target.value)}
          >
            {villages.map((v) => (
              <option key={v.id} value={v.id}>
                {v.label}
              </option>
            ))}
          </select>

          <select
            className="sp-input"
            aria-label="Select month"
            value={yearMonth}
            onChange={(e) => setYearMonth(e.target.value)}
          >
            {MONTH_OPTIONS.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>

          <button type="button" className="sp-btn-secondary sp-btn-sm" onClick={() => void loadForecast()} disabled={loading}>
            <RefreshCw size={14} />
            {loading ? 'Loading...' : 'Refresh'}
          </button>
        </div>
      </div>

      {error && (
        <div className="sp-alert sp-alert-err" role="alert">
          {error}
        </div>
      )}

      {forecast && (
        <>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, fontSize: 13 }}>
            <span className="sp-badge">Village: <strong>{forecast.village_name}</strong></span>
            <span className="sp-badge">Type: <strong>{forecast.village_type.replace(/_/g, ' ')}</strong></span>
            <span className="sp-badge">Verified Households: <strong>{forecast.verified_households}</strong></span>
            <span className="sp-badge">Month: <strong>{forecast.year_month}</strong></span>
          </div>

          <div className="sp-table-wrap">
            <table className="sp-table">
              <thead>
                <tr>
                  <th>Product Group</th>
                  <th>Cadence</th>
                  <th>Predicted Qty</th>
                  <th>Flex Qty</th>
                  <th>Dynamic Tier Status</th>
                  <th>Brand Split &amp; Co-Load</th>
                </tr>
              </thead>
              <tbody>
                {forecast.forecasts.map((item) => {
                  const gatedOff = item.pred_qty <= 0;
                  const ts = item.dynamic_tier_status;
                  return (
                    <tr key={item.product_group} style={{ opacity: gatedOff ? 0.55 : 1 }}>
                      <td>
                        <strong>{item.product_group}</strong>
                        <div className="sp-muted" style={{ fontSize: 12 }}>
                          Active prob: {Math.round(item.pred_active_prob * 100)}%
                        </div>
                      </td>
                      <td>
                        {item.pool_cadence}
                        <div className="sp-muted" style={{ fontSize: 12 }}>
                          {item.pool_window_days}d window
                        </div>
                      </td>
                      <td>
                        <strong>{item.pred_qty.toLocaleString('en-IN')} {item.unit}</strong>
                      </td>
                      <td>
                        {item.pred_flex_qty.toLocaleString('en-IN')} {item.unit}
                        <div className="sp-muted" style={{ fontSize: 12 }}>
                          {Math.round(item.pred_flex_share * 100)}% switchable
                        </div>
                      </td>
                      <td>
                        {ts ? (
                          <div style={{ fontSize: 12 }}>
                            <div>
                              Est. tier price: <strong>₹{ts.current_unit_price ?? '—'}/{item.unit}</strong>
                            </div>
                            {ts.next_tier_qty !== null && ts.remaining_to_next_tier !== null ? (
                              <div className="sp-muted">
                                <TrendingUp size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                                {ts.remaining_to_next_tier} {item.unit} to ₹{ts.next_tier_price}
                                {ts.can_bridge_with_flex ? ' (Flex can bridge)' : ''}
                              </div>
                            ) : (
                              <div style={{ color: '#15803d' }}>Top tier unlocked</div>
                            )}
                          </div>
                        ) : (
                          <span className="sp-muted" style={{ fontSize: 12 }}>Supplier tiers</span>
                        )}
                      </td>
                      <td>
                        {item.brands.length > 0 ? (
                          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12 }}>
                            {item.brands.map((b) => (
                              <div key={b.catalogue_id}>
                                <strong>{b.brand}</strong>: {b.pred_brand_qty} {item.unit} ({Math.round(b.pred_brand_share * 100)}%)
                                {b.co_load_piggyback && (
                                  <span
                                    style={{
                                      marginLeft: 6,
                                      padding: '1px 6px',
                                      borderRadius: 999,
                                      background: '#fef3c7',
                                      color: '#92400e',
                                      fontSize: 11,
                                      fontWeight: 600,
                                    }}
                                  >
                                    Co-load piggyback
                                  </span>
                                )}
                              </div>
                            ))}
                          </div>
                        ) : (
                          <span className="sp-muted" style={{ fontSize: 12 }}>Single brand</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
