/** PM2.5 forecast: one ridge model per day ahead, using only what is known on the day of the forecast. */
import { ok, mean, ridge, rmse, mae } from './core/stats.js';
export const HORIZONS = [1, 2, 3];
/** Inputs for forecasting day i+h from day i. `d` has pm25, temp, rh, wind, rain and time. */
export function inputs(d, i, h) {
  const t = i + h, doy = (Date.parse(d.time[i] + 'T00:00:00Z') / 864e5 + h) * (2 * Math.PI / 365.25), wk = d.pm25.slice(i - 6, i + 1).filter(ok);
  if (i < 6 || wk.length < 5) return null;
  const x = [d.pm25[i], d.pm25[i - 1], mean(wk), d.temp[t], d.rh[t], d.wind[t], Math.log1p(d.rain[t]), d.wind[i], Math.sin(doy), Math.cos(doy)]; return x.every(ok) ? x : null;
}
export function fit(d, h, until = d.time.length) { const X = [], y = []; for (let i = 6; i + h < until; i++) { const x = inputs(d, i, h); if (x && ok(d.pm25[i + h])) { X.push(x); y.push(Math.log(Math.max(1, d.pm25[i + h]))); } } const m = ridge(X, y, 5); return { n: y.length, predict: (x) => Math.exp(m.predict(x)) }; }
/** Trains on everything before the last `hold` days, then scores those days against "same as today". */
export function backtest(d, h, hold = 180) { const cut = d.time.length - hold, m = fit(d, h, cut), out = { time: [], actual: [], model: [], naive: [] }; for (let t = cut; t < d.time.length; t++) { const x = inputs(d, t - h, h); out.time.push(d.time[t]); out.actual.push(d.pm25[t]); out.model.push(x ? m.predict(x) : null); out.naive.push(d.pm25[t - h]); } return { ...out, rmse: rmse(out.actual, out.model), naiveRmse: rmse(out.actual, out.naive), mae: mae(out.actual, out.model) }; }
