"""
Point-in-time S&P 500 membership.

History comes from the fja05680/sp500 GitHub dataset: one row per index
change since 1996, each listing the full constituent set *under the tickers
in use on that date* (originally from Andreas Clenow's "Trading Evolved",
maintained since 2019 from Wikipedia and press releases). That file lags
by a few weeks to months, so the tail up to today is patched from
Wikipedia's current constituents table:

  - additions are dated by the table's "Date added" column;
  - renames (old ticker dropped, new ticker added) are dated by FMP's
    symbol-change feed;
  - removals have no date on Wikipedia, so they are approximated as the
    first post-snapshot addition date (index swaps are usually same-day).
    These are reported in `tail_notes`.

Historical tickers are mixed: some rows use the symbol in use on that date
(Facebook is "FB" before 2022-06-09, "META" after), but many companies are
listed under a later ticker for their whole history (Zimmer as "ZBH" in 2012,
when it traded as ZMH; Cigna as "CI" throughout). So membership for a current
FMP ticker is checked against the symbol it held on each date (from FMP's
symbol-change history) and, failing that, against its later symbols, unless
that later symbol then belonged to a different company (see is_member()).
"""
import bisect
import io
from pathlib import Path

import pandas as pd
import requests_cache

HISTORY_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
               "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
FMP_BASE = "https://financialmodelingprep.com/stable"
HEADERS = {"User-Agent": "iu_finance-scraper/1.0 (personal research project)"}
HISTORY_LOCAL = "sp500_history_local.csv"  # fallback copy of HISTORY_URL

# Pure renames (same company, same SEC filer) missing from FMP's
# symbol-change feed or misdated there, as (date, old symbol, new symbol); an
# entry replaces FMP's for the same rename. Add entries here when the panel
# audit shows a former member that should map to a live ticker.
MANUAL_SYMBOL_CHANGES = [
    ("2020-04-06", "ARNC", "HWM"),  # Arconic Inc. renamed Howmet Aerospace (spun off new Arconic Corp as ARNC)
    ("2016-09-06", "TYC", "JCI"),  # Tyco merged with the old Johnson Controls and took its name and ticker
]
# Entries in FMP's symbol-change feed to leave out, as (old symbol, new symbol):
# wrong ones, and real ones that would move a former member's data away from the
# ticker FMP keeps it under. One bad entry cuts a company off from its earlier
# symbols, so check the panel audit after each rebuild.
IGNORED_SYMBOL_CHANGES = {
    ("MTPD", "META"),    # wrong (dated 2026-10-30): Meta has been META since 2022, FB before
    ("VIAC", "PARA"),    # PARA now belongs to another company; FMP keeps CBS/ViacomCBS under VIAC
    ("DTENU", "DTV"),    # a later security; FMP's DTV statements and prices are DirecTV's to 2015
    ("JCP", "CPPRQ"),    # after its 2020 bankruptcy; FMP keeps J.C. Penney's data under JCP
}
# Members the history file leaves out because two members later shared a ticker,
# as (symbol, first day, last day). Checked against Wikipedia's constituents list
# as it stood at each quarter-end. They were members before the first day too,
# which only needs to cover the panel window.
MISSING_MEMBERS = [
    ("ACE", "2011-10-01", "2016-01-18"),  # took the ticker CB; the history's CB is the old Chubb
    ("TYC", "2011-10-01", "2016-09-05"),  # took the ticker JCI; the history's JCI is the old Johnson Controls
    ("WPI", "2011-10-01", "2013-01-23"),  # Watson, renamed Actavis (ACT), took the ticker AGN;
    ("ACT", "2013-01-24", "2015-03-22"),  # the history's AGN is the old Allergan until Actavis bought it
]
# Symbols the history file uses for a different company before the given date,
# which FMP's symbol-change feed doesn't show (the earlier holder was acquired,
# not renamed): is_member() won't match a later company to them before then.
RECYCLED_HISTORY_SYMBOLS = {
    "CB": "2016-01-19",  # the old Chubb, acquired by ACE (which then took CB)
    "DD": "2017-09-01",  # the old DuPont, merged into DowDuPont (now DD)
}
STALE_HISTORY_DAYS = 120  # warn when the history file's last row is older than this
# A former member renamed more than this many days after leaving the index
# must show continuous trading up to the rename (see _trading_gap).
RENAME_GAP_DAYS = 30


def _to_fmp_ticker(ticker: str) -> str:
    """Wikipedia / the history file write class shares as BRK.B; FMP expects BRK-B."""
    return ticker.strip().replace(".", "-")


class SP500Membership:

    def __init__(self, api_key: str):
        self._session = requests_cache.CachedSession(
            "fmp_cache", expire_after=86400, allowable_codes=(200,)
        )
        self._api_key = api_key
        self.tail_notes: list[str] = []
        self.unresolved: dict[str, pd.Timestamp] = {}
        self.history_last_date: pd.Timestamp | None = None
        # Tail-patch assumptions, {ticker: assumed date}, surfaced in audit().
        self.approx_removals: dict[str, pd.Timestamp] = {}
        self.assumed_adds: dict[str, pd.Timestamp] = {}
        self._symbol_changes = self._fetch_symbol_changes()
        self._dates, self._members = self._build_snapshots()
        self._alias_cache: dict[str, list[tuple]] = {}
        self._run_cache: dict[tuple, pd.Timestamp | None] = {}
        self._gap_cache: dict[tuple, str | None] = {}

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _get(self, url: str, **params):
        resp = self._session.get(url, params=params, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        return resp

    def _fetch_symbol_changes(self) -> pd.DataFrame:
        records = self._get(f"{FMP_BASE}/symbol-change",
                            apikey=self._api_key, limit=100000).json()
        df = pd.DataFrame(records)[["date", "oldSymbol", "newSymbol"]]
        # Drop malformed entries such as "CI B" -> CI and "BLVIS A" -> PEG, which
        # would otherwise cut those companies' alias history at a bogus rename.
        df = df[~(df["oldSymbol"].str.contains(" ") | df["newSymbol"].str.contains(" "))]
        df = df[[pair not in IGNORED_SYMBOL_CHANGES for pair in zip(df["oldSymbol"], df["newSymbol"])]]
        manual = pd.DataFrame(MANUAL_SYMBOL_CHANGES, columns=["date", "oldSymbol", "newSymbol"])
        # A manual entry replaces FMP's for the same rename: FMP now has ARNC -> HWM
        # dated 2020-04-01, but the history file swaps the symbols on 2020-04-06.
        df = pd.concat([df, manual], ignore_index=True).drop_duplicates(["oldSymbol", "newSymbol"], keep="last")
        df["date"] = pd.to_datetime(df["date"])
        df["oldSymbol"] = df["oldSymbol"].map(_to_fmp_ticker)
        df["newSymbol"] = df["newSymbol"].map(_to_fmp_ticker)
        return df.sort_values("date").reset_index(drop=True)

    def _fetch_history(self) -> list[tuple[pd.Timestamp, frozenset]]:
        """The history file from GitHub, saved locally on each successful
        download and read back from that copy if GitHub is unreachable (or
        the file has been moved/renamed upstream)."""
        try:
            text = self._get(HISTORY_URL).text
            Path(HISTORY_LOCAL).write_text(text)
        except Exception as e:
            if not Path(HISTORY_LOCAL).exists():
                raise
            text = Path(HISTORY_LOCAL).read_text()
            self.tail_notes.append(f"WARNING: history download failed ({type(e).__name__}); "
                                   f"using local copy {HISTORY_LOCAL}")
        hist = pd.read_csv(io.StringIO(text))
        snapshots = []
        for d, tickers in zip(pd.to_datetime(hist["date"]), hist["tickers"]):
            missing = {s for s, first, last in MISSING_MEMBERS
                       if pd.Timestamp(first) <= d <= pd.Timestamp(last)}
            snapshots.append((d, frozenset(_to_fmp_ticker(t) for t in tickers.split(",")) | missing))
        return snapshots

    def _fetch_current(self) -> pd.DataFrame:
        table = pd.read_html(io.StringIO(self._get(WIKI_URL).text),
                             attrs={"id": "constituents"})[0]
        return pd.DataFrame({
            "ticker": table["Symbol"].astype(str).map(_to_fmp_ticker),
            "added": pd.to_datetime(table["Date added"], errors="coerce"),
        })

    def _build_snapshots(self) -> tuple[list[pd.Timestamp], list[frozenset]]:
        """History-file snapshots, plus synthetic snapshots replaying the
        changes between its last row and today's Wikipedia list."""
        snapshots = self._fetch_history()
        last_date, last_set = snapshots[-1]
        self.history_last_date = last_date
        age = (pd.Timestamp.today() - last_date).days
        if age > STALE_HISTORY_DAYS:
            self.tail_notes.append(f"WARNING: history file ends {last_date.date()} ({age} days ago); "
                                   f"the Wikipedia-patched tail is long and removal dates are approximate")
        current = self._fetch_current()
        now_set = frozenset(current["ticker"])

        added = now_set - last_set
        removed = last_set - now_set

        events: list[tuple[pd.Timestamp, str, str]] = []  # (date, "+"/"-", ticker)

        # Renames: an old ticker that dropped out and a new one that came in,
        # linked by an FMP symbol change after the history file's last row.
        sc = self._symbol_changes
        renames = sc[(sc["date"] > last_date)
                     & sc["oldSymbol"].isin(removed) & sc["newSymbol"].isin(added)]
        for _, r in renames.iterrows():
            events += [(r["date"], "-", r["oldSymbol"]), (r["date"], "+", r["newSymbol"])]
        added -= set(renames["newSymbol"])
        removed -= set(renames["oldSymbol"])

        added_dates = current.set_index("ticker")["added"]
        for t in sorted(added):
            d = added_dates.get(t)
            if pd.isna(d) or d <= last_date:
                d = last_date + pd.Timedelta(days=1)
                self.assumed_adds[t] = d
                self.tail_notes.append(f"{t}: in current list but no post-{last_date.date()} "
                                       f"add date; assumed added {d.date()}")
            events.append((d, "+", t))

        if removed:
            add_dates = [d for d, op, _ in events if op == "+"]
            d = min(add_dates) if add_dates else pd.Timestamp.today().normalize()
            for t in sorted(removed):
                events.append((d, "-", t))
                self.approx_removals[t] = d
            self.tail_notes.append(f"removal dates unknown for {sorted(removed)}; "
                                   f"approximated as {d.date()}")

        members = set(last_set)
        for d in sorted({e[0] for e in events}):
            for _, op, t in (e for e in events if e[0] == d):
                (members.add if op == "+" else members.discard)(t)
            snapshots.append((d, frozenset(members)))

        return [d for d, _ in snapshots], [m for _, m in snapshots]

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def members_on(self, date) -> frozenset:
        """Constituent tickers (as of that date's symbols) on `date`; empty before 1996."""
        i = bisect.bisect_right(self._dates, pd.Timestamp(date)) - 1
        return self._members[i] if i >= 0 else frozenset()

    def aliases(self, ticker: str) -> list[tuple]:
        """[(symbol, valid_from, valid_to)] for a current ticker, walking FMP
        symbol changes backward. None bounds are open-ended.

        The walk stops when the symbol was last *given up* by someone else
        more recently than it was taken on (ticker recycling), so an
        unrelated earlier holder of the symbol is never attributed to us.
        """
        ticker = _to_fmp_ticker(ticker).upper()
        if ticker in self._alias_cache:
            return self._alias_cache[ticker]

        sc = self._symbol_changes
        out = []
        symbol, upper = ticker, None
        for _ in range(20):  # guard against cycles
            before = sc if upper is None else sc[sc["date"] < upper]
            taken = before[before["newSymbol"] == symbol]
            given = before[before["oldSymbol"] == symbol]
            t_date = taken["date"].max() if len(taken) else None
            g_date = given["date"].max() if len(given) else None
            if t_date is None or (g_date is not None and g_date > t_date):
                out.append((symbol, g_date, upper))
                break
            out.append((symbol, t_date, upper))
            # Several same-day changes into this symbol (e.g. MYL->VTRS and
            # the when-issued VTRSV->VTRS): prefer the one that was an index
            # member the day before.
            olds = taken.loc[taken["date"] == t_date, "oldSymbol"].tolist()
            prior = self.members_on(t_date - pd.Timedelta(days=1))
            symbol = next((s for s in olds if s in prior), olds[-1])
            upper = t_date

        self._alias_cache[ticker] = out
        return out

    def _forward_chain(self, symbol: str, as_of) -> list[tuple[str, pd.Timestamp]]:
        """FMP symbol changes after `as_of`, followed forward:
        [(new_symbol, change_date), ...] (e.g. CBS -> VIAC -> PARA)."""
        sc = self._symbol_changes
        after = pd.Timestamp(as_of)
        chain = []
        for _ in range(20):  # guard against cycles
            nxt = sc[(sc["oldSymbol"] == symbol) & (sc["date"] > after)]
            if nxt.empty:
                break
            row = nxt.iloc[0]  # earliest change after `after`
            symbol, after = row["newSymbol"], row["date"]
            chain.append((symbol, after))
        return chain

    def current_symbol(self, symbol: str, as_of) -> str:
        """Follow FMP symbol changes forward from `as_of` to the symbol's
        latest ticker (e.g. FB seen in 2020 -> META)."""
        chain = self._forward_chain(symbol, as_of)
        return chain[-1][0] if chain else symbol

    def audit(self, start, end=None) -> pd.DataFrame:
        """One row per as-of symbol in the index at any point between `start`
        and `end` (default: today), documenting how it maps into the panel
        universe and every assumption behind that:

          symbol          ticker as it appears in the membership history
          first_in_index  first date in the index under this symbol (since 1996)
          last_in_index   last date in the index under this symbol (blank if current)
          panel_ticker    FMP ticker used for its data (blank if excluded)
          status          current member / renamed / former member / unresolved
          rename_chain    FMP symbol changes after it left, e.g. "META (2022-06-09)"
          notes           tail-patch approximations and exclusion reasons

        Mapping: each symbol is followed forward from the last date it was in
        the index; the mapped ticker is used only if its own alias history
        confirms it was that member, else the original symbol is used
        (typically a removed or delisted company). Symbols that can't be
        confirmed either way — usually a delisted company whose ticker has
        since been reused, so FMP would serve the wrong company's data — are
        "unresolved" and excluded.
        """
        start = pd.Timestamp(start)
        end = pd.Timestamp(end) if end is not None else pd.Timestamp.today()
        i0 = max(bisect.bisect_right(self._dates, start) - 1, 0)
        i1 = bisect.bisect_right(self._dates, end)
        in_window = set().union(*self._members[i0:i1])

        # last = last snapshot listing the symbol; it stayed a member until
        # the day before the following snapshot (last_day).
        first, last, last_day = {}, {}, {}
        for i, (d, members) in enumerate(zip(self._dates, self._members)):
            for s in members & in_window:
                first.setdefault(s, d)
                last[s] = d
                if i + 1 < len(self._dates):
                    last_day[s] = self._dates[i + 1] - pd.Timedelta(days=1)
        current = self._members[-1]
        hist_end = self.history_last_date.date()

        rows = []
        for s in sorted(in_window):
            # Membership in the window ends at min(last, end); map from there.
            as_of = min(last[s], self._dates[i1 - 1])
            chain = self._forward_chain(s, as_of)
            t = chain[-1][0] if chain else s
            notes = []
            left = last_day.get(s, last[s])
            gap = (chain and s not in current and self.is_member(t, as_of)
                   and self._trading_gap(t, left, chain[0][1]))
            if s in current:
                panel, status = s, "current member"
            elif gap:
                panel, status = "", "unresolved"
                notes.append(f"excluded: {t}'s price history has {gap}, so the "
                             f"{s} -> {t} rename belongs to a later company reusing the "
                             f"ticker (or a relisting after bankruptcy), not this member")
            elif chain and self.is_member(t, as_of):
                panel, status = t, "renamed"
            elif self.is_member(s, as_of):
                panel, status = s, "former member"
                if chain:
                    notes.append(f"later symbol {t} not confirmed as the same company; "
                                 f"using {s}")
            else:
                panel, status = "", "unresolved"
                notes.append(self._unresolved_reason(s, last_day.get(s, last[s]), chain))
            if s in self.approx_removals:
                notes.append(f"removal date unknown (history file ends {hist_end}); "
                             f"approximated as {self.approx_removals[s].date()}")
            if s in self.assumed_adds:
                notes.append(f"add date unknown; assumed {self.assumed_adds[s].date()}")
            rows.append({
                "symbol": s,
                "first_in_index": first[s].date(),
                "last_in_index": "" if s in current else last_day[s].date(),
                "panel_ticker": panel,
                "status": status,
                "rename_chain": " -> ".join(f"{n} ({d.date()})" for n, d in chain),
                "notes": "; ".join(notes),
            })
        audit = pd.DataFrame(rows)
        # Other index symbols mapped to the same panel ticker (normally the
        # same company before/after a rename, e.g. FI and FISV) — listed so
        # any wrong merge of two different companies is visible.
        mapped = audit[audit["panel_ticker"] != ""]
        groups = mapped.groupby("panel_ticker")["symbol"].apply(list)
        audit["shares_panel_ticker_with"] = [
            ", ".join(x for x in groups.get(p, []) if x != s) if p else ""
            for s, p in zip(audit["symbol"], audit["panel_ticker"])
        ]
        self.unresolved = {r.symbol: last[r.symbol]
                           for r in audit.itertuples() if r.status == "unresolved"}
        return audit

    def _trading_gap(self, ticker: str, left: pd.Timestamp, renamed: pd.Timestamp) -> str | None:
        """For a member renamed more than RENAME_GAP_DAYS after leaving the
        index, check `ticker` traded continuously from `left` to `renamed`.
        A dormant stretch means the old symbol was delisted and later reused
        by a new listing, which FMP's symbol-change feed doesn't record
        (e.g. Praxair's PX, reused by P10 Inc. and renamed RPC in 2026).
        Returns a description of the gap, or None if trading was continuous."""
        if renamed <= left + pd.Timedelta(days=RENAME_GAP_DAYS):
            return None
        key = (ticker, left, renamed)
        if key not in self._gap_cache:
            records = self._get(f"{FMP_BASE}/historical-price-eod/full", symbol=ticker,
                                apikey=self._api_key,
                                **{"from": (left - pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
                                   "to": renamed.strftime("%Y-%m-%d")}).json()
            dates = pd.Series(sorted(pd.Timestamp(r["date"]) for r in records))
            limit = pd.Timedelta(days=RENAME_GAP_DAYS)
            if dates.empty:
                gap = f"no prices between {left.date()} and {renamed.date()}"
            elif dates.iloc[0] > left + limit:
                gap = f"no prices from {left.date()} until {dates.iloc[0].date()}"
            elif dates.diff().max() > limit:
                i = dates.diff().idxmax()
                gap = f"a trading gap from {dates[i - 1].date()} to {dates[i].date()}"
            else:
                gap = None
            self._gap_cache[key] = gap
        return self._gap_cache[key]

    def _unresolved_reason(self, symbol: str, left: pd.Timestamp, chain: list) -> str:
        """Why an index symbol can't be matched to FMP data, naming the other
        company when the ticker was taken over by one."""
        sc = self._symbol_changes
        reused = sc[(sc["newSymbol"] == symbol) & (sc["date"] > left)]
        if len(reused):
            r = reused.iloc[0]
            return (f"excluded: ticker reused by another company ({r['oldSymbol']} renamed to "
                    f"{symbol} on {r['date'].date()}), so FMP data under {symbol} is not this company")
        if chain:
            t = chain[-1][0]
            return (f"excluded: renamed to {t}, but {t} isn't confirmed as the same company "
                    f"(ticker likely reused, or a later rename is missing from the FMP feed)")
        return "excluded: no FMP symbol history links this ticker to a current company"

    def universe(self, start, end=None) -> list[str]:
        """Panel tickers of every company in the index at any point between
        `start` and `end`, including since-removed and delisted members — the
        survivorship-free backtest universe. See audit() for the mapping;
        excluded symbols are listed in `self.unresolved`.
        """
        audit = self.audit(start, end)
        return sorted(set(audit.loc[audit["panel_ticker"] != "", "panel_ticker"]))

    def is_member(self, ticker: str, date) -> bool:
        """Whether `ticker`'s company was in the index on `date`: under the
        symbol it held then or, since the history file often lists a company
        under a later ticker, under one of its later symbols. A later symbol
        counts only if the history lists it without a break from `date` until
        this company took it (a break means an earlier holder left the index
        and the ticker was reused, e.g. TECO Energy's TE, later FREY's), and
        not while it belonged to someone else: given up in a FMP symbol change
        before this company took it (e.g. IR before 2020 is Trane's, not
        Gardner Denver's), or listed in RECYCLED_HISTORY_SYMBOLS.
        """
        date = pd.Timestamp(date)
        members = self.members_on(date)
        aliases = self.aliases(ticker)
        sc = self._symbol_changes
        for i, (symbol, start, end) in enumerate(aliases):
            if (start is None or date >= start) and (end is None or date < end):
                if symbol in members:
                    return True
                for later, taken, _ in aliases[:i]:
                    recycled = RECYCLED_HISTORY_SYMBOLS.get(later)
                    since = self._listed_since(later, taken)
                    held_by_other = (((sc["oldSymbol"] == later) & (sc["date"] > date)
                                      & (sc["date"] <= taken)).any()
                                     or (recycled is not None and date < pd.Timestamp(recycled)))
                    if since is not None and date >= since and not held_by_other:
                        return True
                return False
        return False

    def _listed_since(self, symbol: str, until: pd.Timestamp) -> pd.Timestamp | None:
        """Start of the unbroken run of history snapshots listing `symbol` that
        ends within RENAME_GAP_DAYS before `until` (a merger can take the
        company out of the index a few days before its new ticker starts, as
        Dr Pepper Snapple's did before it became KDP); None if there is none."""
        key = (symbol, until)
        if key not in self._run_cache:
            i = bisect.bisect_left(self._dates, until) - 1
            while (i >= 0 and symbol not in self._members[i]
                   and self._dates[i] >= until - pd.Timedelta(days=RENAME_GAP_DAYS)):
                i -= 1
            since = None
            while i >= 0 and symbol in self._members[i]:
                since = self._dates[i]
                i -= 1
            self._run_cache[key] = since
        return self._run_cache[key]
