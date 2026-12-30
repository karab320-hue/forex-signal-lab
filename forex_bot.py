import time,sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests,streamlit as st,plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from zoneinfo import ZoneInfo

MARKETS={'AUD/USD':'AUDUSD','USD/MXN':'MXN','USD/CAD':'CAD','GBP/USD':'GBPUSD','EUR/USD':'EURUSD','USD/JPY':'JPY'}
ET=ZoneInfo('America/New_York')
DB=Path(__file__).with_name('forex_three_way.sqlite')
Q=pd.Timedelta(minutes=15)
def label(t):
    return t.tz_convert(ET).strftime('%b %d · %I:%M %p')
def price(name,p):
    return 'pending' if pd.isna(p) else format(p,'.3f' if name=='USD/JPY' else '.5f')
def parse(raw,symbol,minutes=5):
    data=raw['chart']['result'][0]
    if data['meta']['symbol']!=symbol+'=X' or data['meta']['dataGranularity']!=str(minutes)+'m':
        raise ValueError('Unexpected feed')
    expected=next(k for k,v in MARKETS.items() if v==symbol)
    meta=data['meta']
    if meta.get('currency')!=expected[-3:] or meta.get('instrumentType')!='CURRENCY' or (meta.get('shortName') and meta['shortName']!=expected):
        raise ValueError('Unexpected quote direction')
    # Discard the trailing live quote and any off-grid ticks.
    ts=pd.to_datetime(data['timestamp'],unit='s',utc=True)
    d=pd.DataFrame(data['indicators']['quote'][0],index=ts).iloc[:-1].copy()
    d=d[d.index==d.index.floor(f'{minutes}min')].sort_index()
    d.index+=pd.Timedelta(minutes=minutes)
    d=d[~d.index.duplicated(keep='last')].dropna(subset=['open','high','low','close'])
    d=d[(d.close>0)&(d.high>=d.low)][['open','high','low','close']]
    if d.empty: raise ValueError('No usable candles')
    return d
@st.cache_data(ttl=21600,show_spinner=False,max_entries=60)
def download(symbol,span,minutes,bucket):
    url=f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}%3DX'
    r=requests.get(url,params={'interval':str(minutes)+'m','range':span},timeout=20,headers={'User-Agent':'Mozilla/5.0'})
    r.raise_for_status()
    return parse(r.json(),symbol,minutes)

def feed(name):
    sym=MARKETS[name]
    parts=[]; errors=[]
    for span,ttl in [('60d',14400),('5d',120)]:
        try: parts.append(download(sym,span,5,int(time.time()/ttl)))
        except Exception as e: errors.append(f'{span} data unavailable ({type(e).__name__})')
    # Some pairs occasionally have no recent 5-minute response.
    if not parts or max(p.index[-1] for p in parts)<pd.Timestamp.now(tz='UTC')-Q:
        try:
            one=download(sym,'5d',1,int(time.time()/120))
            groups=one.resample('5min',label='right',closed='right')
            five=groups.agg(dict(open='first',high='max',low='min',close='last'))
            five=five.loc[groups.size().eq(5)]
            if not five.empty:
                parts.append(five)
                errors=[e for e in errors if not e.startswith('5d')]
                errors.append('Using complete five-minute bars built from minute data.')
        except Exception: errors.append('Minute fallback unavailable')
    if not parts: return None,errors
    d=pd.concat(parts)
    return d[~d.index.duplicated(keep='last')].sort_index(),errors

def indicators(d):
    c=d.close
    change=c.diff()
    f=pd.DataFrame(index=c.index)
    for n in (1,3,6,12):
        f['r'+str(n)]=c.pct_change(n,fill_method=None)
    for n in (5,9,20):
        f['ema'+str(n)]=c/c.ewm(span=n,adjust=False).mean()-1
    f['risk']=f.r1.rolling(12).std()
    f['rsi']=100*change.clip(lower=0).rolling(14).sum()/change.abs().rolling(14).sum().replace(0,np.nan)
    f['rsi']=f.rsi.fillna(50)
    f['momentum']=c.pct_change(4,fill_method=None)
    f['range']=(d.high-d.low)/c
    return f.replace([np.inf,-np.inf],np.nan)

def quarters(d):
    # Require the actual boundary candle, not a stale earlier quote.
    q=d.resample('15min',label='right',closed='right').agg(
        dict(open='first',high='max',low='min',close='last'))
    q['close']=d.close.reindex(q.index)
    return q

def fit(d,t):
    bars=quarters(d.loc[:t-Q])
    f=indicators(bars)
    c=bars.close
    # Features ending at s predict close(s+30) > close(s+15).
    valid=c.notna().rolling(13).sum().eq(13)
    x=f[valid & c.shift(-1).notna() & c.shift(-2).notna()].dropna()
    y=np.sign(c.shift(-2)-c.shift(-1)).loc[x.index].astype(int)
    if len(y)<180: raise ValueError('Need more trading history')
    if t-Q not in f.index or not valid.get(t-Q,False) or f.loc[t-Q].isna().any():
        raise ValueError('Waiting for 13 consecutive quarters after a gap')
    a,b=int(len(y)*.6),int(len(y)*.8)
    scores=[]; predictions=[]
    for title,cols in [('Standard',['r1','r3','r6','r12','risk','rsi','momentum']),('Trend',list(f.columns))]:
        z=x[cols]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
        model.fit(z.iloc[:a-2],y.iloc[:a-2])
        if len(model.classes_)!=3 or y.iloc[a:b-2].nunique()!=3:
            raise ValueError('Need all three directions in fit and calibration data')
        def raw(u): return model.decision_function(u)
        cal=LogisticRegression(max_iter=300).fit(raw(z.iloc[a:b-2]),y.iloc[a:b-2])
        p=cal.predict_proba(raw(z.iloc[b:]))
        down,flat,up=cal.predict_proba(raw(f.loc[[t-Q],cols]))[0]
        predictions.extend([float(up),float(down)])
        target=y.iloc[b:].to_numpy()
        scores.append(dict(Model=title,Fit=a-2,Calibration=b-a-2,Test=len(p),
            Accuracy=round(float(np.mean((p.argmax(axis=1)-1)==target)),4),
            Majority=round(float(np.mean(target==y.iloc[:a-2].mode().iloc[0])),4),
            Flat_rate=round(float(np.mean(target==0)),4),
            Brier=round(float(np.mean(((p-np.eye(3)[target+1])**2).sum(axis=1))),4)))
    return predictions,scores

@st.cache_data(max_entries=50,show_spinner=False)
def trained(name,t,_d):
    return fit(_d,t)

def tracker(db,name,d,asof):
    c=quarters(d).close
    for s, in db.execute('select start from forecasts where market=? and outcome is null',(name,)).fetchall():
        date=pd.Timestamp(s,unit='s',tz='UTC')
        ref,end=c.get(date),c.get(date+Q)
        if date<=asof and pd.notna(ref):
            db.execute('update forecasts set reference=? where market=? and start=?',(float(ref),name,s))
            if date+Q<=asof and pd.notna(end):
                db.execute('update forecasts set finish=?,outcome=? where market=? and start=?',
                           (float(end),int(np.sign(end-ref)),name,s))

def session(t):
    e=t.tz_convert(ET)
    return e.weekday()!=5 and not(e.weekday()==6 and e.hour<17 or e.weekday()==4 and e.hour>=17)

def snapshot(name,d,t,db):
    s=int(t.timestamp())
    last=d.index[-1]
    tracker(db,name,d,last)
    stats=[]; note=''
    try:
        if not session(t): raise ValueError('Scheduled break')
        if last<t-Q or t-Q not in d.index: raise ValueError('Delayed or closed • waiting for data')
        p,stats=trained(name,t,d)
        now=int(time.time())
        if s<=now<s+900:
            db.execute('insert or ignore into forecasts(market,start,recorded,up,down,trend,trend_down,late) values(?,?,?,?,?,?,?,?)',
                (name,s,now,*p,int(now-s>=60)))
    except ValueError as e: note=str(e)
    rec=db.execute('select up,down,trend,trend_down,late from forecasts where market=? and start=?',(name,s)).fetchone()
    return rec,stats,note

def chart(name,d,minute):
    if minute:
        try:
            one=download(MARKETS[name],'5d',1,int(time.time()/120))
            one=one.loc[:pd.Timestamp.now(tz='UTC')-pd.Timedelta(minutes=10)]
            if one.index[-1]<d.index[-1]-pd.Timedelta(minutes=5): raise ValueError()
            d=one
        except Exception:
            st.caption('Minute feed unavailable. Showing five-minute bars.')
            minute=False
    d=d.tail(300)
    f=indicators(d).iloc[-1]
    st.subheader(name+' indicators')
    st.caption(f'{"1" if minute else "5"} min candles • last bar ends {label(d.index[-1])} ET • RSI {f.rsi:.1f}  |  4-bar change {f.momentum:+.3%}  |  12-bar volatility {f.risk:.3%}')
    k=d.tail(100); x=k.index.tz_convert(ET).strftime('%m/%d %H:%M')
    fig=go.Figure(go.Candlestick(x=x,open=k.open,high=k.high,low=k.low,close=k.close,name=name))
    for n,color in [(5,'#16a34a'),(9,'#eab308'),(20,'#2563eb')]:
        fig.add_scatter(x=x,y=d.close.ewm(span=n,adjust=False).mean().tail(100),name=f'EMA {n}',line=dict(color=color,width=1.7))
    fig.update_layout(xaxis_rangeslider_visible=False,height=420,margin=dict(t=10,l=5,r=5,b=5),legend_orientation='h')
    fig.update_xaxes(type='category',nticks=7)
    st.plotly_chart(fig,width='stretch')

def cell(rec):
    if not rec: return 'Waiting / unavailable'
    p,q,_,_,late=rec
    signal,color=('UP','#16a34a') if p>=.55 else ('DOWN','#dc2626') if q>=.55 else ('NO TRADE','#8795a8')
    return f"""<b style="color:{color}">{signal}</b> {' · Reconstructed late' if late else ''}
    <br><span style="color:#16a34a">UP {p:.2%}</span> · <span style="color:#dc2626">DOWN {q:.2%}</span> · FLAT {1-p-q:.2%}
    <div style="display:flex;background:#8795a8;height:7px;border-radius:8px;overflow:hidden;margin-top:6px"><div style="height:7px;width:{p*100}%;background:#16a34a"></div><div style="margin-left:auto;background:#dc2626;width:{q*100}%;height:7px"></div></div>"""

@st.fragment(run_every=1)
def timer():
    now=int(time.time()); rem=900-now%900
    st.metric('Next 15-minute interval',f'{rem//60:02}:{rem%60:02}')

@st.fragment(run_every=15)
def panel(name,minute):
    with ThreadPoolExecutor(6) as pool: feeds=dict(zip(MARKETS,pool.map(feed,MARKETS)))
    t=pd.Timestamp.now(tz='UTC').floor('15min')
    st.subheader('Forex predictions')
    st.write(f"**Fixed interval · {label(t)} – {(t+Q).tz_convert(ET):%I:%M %p} ET**")
    html='<table style="width:100%"><thead><tr><th>Pair · delayed rate</th><th>15 minutes · frozen</th></tr></thead><tbody>'
    scores=[]; compare=[]; warnings=[]
    with sqlite3.connect(DB,timeout=20) as db,threadpool_limits(1):
        db.execute('create table if not exists forecasts(market text,start integer,recorded integer,up real,down real,trend real,trend_down real,late integer,reference real,finish real,outcome integer,primary key(market,start))')
        for n,(d,errs) in feeds.items():
            warnings.extend([n+' · '+e for e in errs])
            quote='No quotes'; rec=None; note=''
            if d is not None:
                d=d.loc[:pd.Timestamp.now(tz='UTC')-pd.Timedelta(minutes=10)]
                if d.empty: note='No eligible data yet'
                if not d.empty:
                    quote=price(n,d.close.iloc[-1])+' · '+label(d.index[-1])+' ET'
                    try:
                        rec,stats,note=snapshot(n,d,t,db)
                        scores.extend([dict(Market=n,**r) for r in stats])
                        if rec: compare.append({'Market':n,'Standard UP':f'{rec[0]:.1%}','Trend UP':f'{rec[2]:.1%}'})
                    except Exception as e: warnings.append(n+' · '+str(e))
            html+=f'<tr><td style="padding:12px"><b>{n}</b> · {MARKETS[n]}=X<br><small>{quote}</small></td><td style="padding:12px">{cell(rec)}<br><small>{note}</small></td></tr>'
        log=pd.read_sql_query('select * from forecasts order by start desc',db)
    st.markdown(html+'</tbody></table>',unsafe_allow_html=True)
    st.caption('UP means the interval ends above its starting exchange rate. DOWN means lower. FLAT means unchanged. NO TRADE means neither side reaches 55%. Displayed quotes are delayed and may differ from the starting price.')
    if warnings: st.caption(' • '.join(warnings))
    if feeds[name][0] is not None:
        visible=feeds[name][0].loc[:pd.Timestamp.now(tz='UTC')-pd.Timedelta(minutes=10)]
        if not visible.empty: chart(name,visible,minute)
    with st.expander('Experimental comparison and historical tests'):
        st.write('Standard vs. trend model. The forecast table uses Standard.')
        st.dataframe(compare)
        st.caption('Chronological 60/20/20 split with two observations excluded between blocks. Majority uses the training majority. Lower Brier is better. Historical tests are exploratory.')
        st.dataframe(scores)
    st.subheader('Forward accuracy')
    done=log[(log.late==0)&log.outcome.notna()].copy()
    if done.empty: st.info('Waiting for on-time intervals to settle on the delayed feed.')
    else:
        done['flat']=1-done.up-done.down
        done['hit']=(done[['down','flat','up']].to_numpy().argmax(axis=1)-1)==done.outcome
        done['always_up']=done.outcome.eq(1)
        done['error2']=(done.up-done.outcome.eq(1))**2+(done.flat-done.outcome.eq(0))**2+(done.down-done.outcome.eq(-1))**2
        done['signal_hit']=done.hit.astype(float).where((done.up>=.55)|(done.down>=.55))
        st.dataframe(done.groupby('market').agg(Intervals=('hit','size'),Accuracy=('hit','mean'),Signals=('signal_hit','count'),Signal_accuracy=('signal_hit','mean'),Brier=('error2','mean'),Always_UP=('always_up','mean')))
    st.caption('Accuracy includes all on-time calls by most likely class. Signal accuracy excludes NO TRADE. Forecasts first saved after the first minute are excluded from both.')
    for k in ['start','recorded']: log[k]=pd.to_datetime(log[k],unit='s',utc=True).dt.tz_convert(ET)
    log['flat']=1-log.up-log.down
    st.download_button('Export forecast history',log.to_csv(index=False),'forex_history.csv')
    with st.expander('Recent forecasts'): st.dataframe(log.head(50))
    st.caption('The app uses a shared local forecast log. Use a private deployment. Keep this dashboard open for automatic logging. Local history can reset on cloud restarts. Export regularly.')

def main():
    st.set_page_config(page_title='Forex Signal Lab · 15 Minute',layout='wide')
    st.title('Forex Signal Lab — 15 Minute')
    st.caption('PAPER RESEARCH   /   Yahoo Finance FX • Eastern time • No orders')
    st.info('UP means one unit of the first currency buys more of the second. UP on EUR/USD means a stronger euro. UP on USD/JPY means a stronger dollar.')
    st.caption('Inputs end 15 minutes before each interval. The delayed reference rate and outcome arrive later. These forecasts do not predict a specific exchange settlement.')
    names=list(MARKETS)
    a,b,c=st.columns([2,1,1])
    name=a.selectbox('Detailed chart',names)
    minute=b.selectbox('Candle size',['1 minute','5 minutes'])=='1 minute'
    with c: timer()
    panel(name,minute)
    with st.expander('Method and limitations'):
        st.write('Each market has two regularized logistic models with separate probability calibration. Training uses up to 60 days of five-minute currency candles aggregated to quarters. Input features include returns, volatility, momentum and RSI. Trend adds EMA distances and candle range. A quarter uses its last available quote. Quotes refresh about every two minutes. Quotes are indicative. Bid-ask spreads and fees are excluded. Missing bars, exchange breaks and thin trading can interrupt estimates. The schedule is approximate and holidays may differ. No profitability or calibrated live accuracy has been established.')
if __name__=='__main__': main()
