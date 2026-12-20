"""Visual components for the app. Pure HTML/CSS/SVG strings, no Streamlit import (easy to test).

Theme-agnostic: text inherits Streamlit's colour, and surfaces use translucent grey, so
the same CSS works in Light and Dark mode.
  local base = teal | remote relative = slate/indigo | stress = amber
Headings use a serif (Source Serif 4 / Georgia), body a humanist sans (Source Sans 3 / system).
Meaning never depends on colour alone: every bar, node, and tile also carries text.
"""
from __future__ import annotations

import base64
import html as _html
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_ASSETS = Path(__file__).resolve().parent.parent / "assets"


@lru_cache(maxsize=4)
def _png_data_uri(name: str) -> str:
    p = _ASSETS / name
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


CSS = """
:root{--line:rgba(128,128,128,.24);--wash:rgba(128,128,128,.07);--wash-hi:rgba(128,128,128,.14);
--primary:#D81610;--primary-deep:#B0110C;--primary-soft:rgba(216,22,16,.08);
--local:#14A39B;--local-soft:rgba(20,163,155,.12);
--remote:#7C89A6;--remote-soft:rgba(124,137,166,.12);
--stress:#D81610;--stress-soft:rgba(216,22,16,.11);--against:#64748B;}
html,body,[class*="css"]{font-family:'Source Sans 3',system-ui,'Segoe UI',Roboto,sans-serif;-webkit-text-size-adjust:100%;}
*,*::before,*::after{box-sizing:border-box;}
.block-container{max-width:1140px;padding-top:clamp(1rem,2.5vw,1.7rem);padding-left:clamp(.75rem,2.5vw,1.5rem);padding-right:clamp(.75rem,2.5vw,1.5rem);padding-bottom:3.5rem;}
h1,h2,h3{font-family:'Source Serif 4',Georgia,serif!important;letter-spacing:-0.01em;}
p,li,label{font-size:1.01rem;line-height:1.58;}
footer{visibility:hidden;}
div[data-baseweb="tab-list"]{overflow-x:auto;flex-wrap:nowrap!important;-webkit-overflow-scrolling:touch;scrollbar-width:none;gap:2px;}
div[data-baseweb="tab-list"]::-webkit-scrollbar{display:none;}
button[data-baseweb="tab"]{font-size:1rem;font-weight:600;padding:0.72rem 1.05rem;border-radius:10px 10px 0 0;white-space:nowrap;flex:0 0 auto;transition:background-color .15s ease,color .15s ease;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--primary)!important;}
div[data-baseweb="tab-highlight"]{background-color:var(--primary)!important;height:3px!important;border-radius:3px;}
button[kind="primary"]{background-color:var(--primary)!important;border-color:var(--primary)!important;color:#fff!important;border-radius:10px!important;font-weight:600!important;transition:background-color .15s ease,transform .12s ease;}
button[kind="primary"]:hover{background-color:var(--primary-deep)!important;border-color:var(--primary-deep)!important;transform:translateY(-1px);}
[data-testid="stSidebar"]{border-right:1px solid var(--line);}
.vbx-brand{display:flex;align-items:center;gap:14px;margin-bottom:.25rem;}
.vbx-brand-mark{width:clamp(42px,8vw,56px);height:auto;flex:0 0 auto;display:block;
filter:drop-shadow(0 0 2px rgba(255,255,255,.88)) drop-shadow(0 3px 10px rgba(0,0,0,.18));}
.vbx-brand-side{display:flex;align-items:center;gap:10px;margin-bottom:.85rem;padding-bottom:.65rem;border-bottom:1px solid var(--line);}
.vbx-brand-side img{width:38px;height:auto;flex:0 0 38px;display:block;
filter:drop-shadow(0 0 2px rgba(255,255,255,.88)) drop-shadow(0 2px 8px rgba(0,0,0,.18));}
.vbx-brand-side span{font-family:'Source Serif 4',Georgia,serif;font-size:1.35rem;font-weight:700;letter-spacing:-0.02em;}
.vbx-brand-side span b{color:var(--primary);}
.vbx-hero{padding:clamp(1rem,2.5vw,1.35rem) clamp(1rem,3vw,1.65rem);border:1px solid var(--line);border-left:4px solid var(--primary);border-radius:16px;
background:var(--wash);margin-bottom:1.25rem;}
.vbx-hero h1{font-size:clamp(1.75rem,4.4vw,2.45rem);margin:0;font-weight:700;letter-spacing:-0.025em;}
.vbx-hero h1 b{color:var(--primary);}
.vbx-hero p{opacity:.82;font-size:clamp(.96rem,2vw,1.06rem);max-width:64ch;margin:.3rem 0 0 0;}
.vbx-kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,155px),1fr));gap:12px;margin:.8rem 0 1.2rem 0;}
.vbx-kpi{border:1px solid var(--line);border-radius:14px;padding:.9rem 1.05rem;background:var(--wash);}
.vbx-kpi .kval{font-family:'Source Serif 4',Georgia,serif;font-size:1.5rem;font-weight:700;line-height:1.15;}
.vbx-kpi .klbl{font-size:.86rem;opacity:.74;margin-top:.22rem;}
.vbx-card-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:14px;margin:.8rem 0 1.35rem 0;}
.vbx-card{border:1px solid var(--line);border-radius:14px;padding:1.05rem 1.15rem;background:var(--wash);
transition:transform .16s ease,border-color .16s ease;}
.vbx-card:hover{transform:translateY(-2px);border-color:var(--primary);}
.vbx-card .cicon{display:inline-block;font-size:.74rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
padding:2px 9px;border-radius:999px;background:var(--wash-hi);color:var(--primary);margin-bottom:.5rem;}
.vbx-card .ctitle{font-family:'Source Serif 4',Georgia,serif;font-size:1.14rem;font-weight:600;margin-bottom:.25rem;}
.vbx-card .cdesc{font-size:.93rem;opacity:.78;line-height:1.45;}
.vbx-eq{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:.85rem 1.1rem;border:1px solid var(--line);
border-radius:16px;background:var(--wash);margin:.5rem 0 1rem 0;}
.vbx-eq .eq-part{padding:.38rem .8rem;border-radius:10px;border:1.5px solid var(--local);background:var(--local-soft);font-weight:600;font-size:1.05rem;}
.vbx-eq .eq-aff{padding:.38rem .8rem;border-radius:10px;border:1.5px solid var(--line);background:var(--wash-hi);font-weight:600;font-size:1.05rem;color:var(--primary);}
.vbx-eq .eq-op{font-size:1.25rem;font-weight:700;opacity:.6;}
.vbx-eq .eq-res{display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:.32rem .75rem;border-radius:12px;
border:1.5px solid var(--stress);background:var(--wash);}
.vbx-eq .eq-word{font-family:'Source Serif 4',Georgia,serif;font-size:1.2rem;font-weight:700;margin-right:6px;}
.vbx-syl-pill{display:inline-flex;flex-direction:column;align-items:center;padding:2px 8px;border-radius:8px;
border:1px solid var(--line);background:var(--wash);font-size:.9rem;line-height:1.15;}
.vbx-syl-pill.hit{border-color:var(--stress);background:var(--stress-soft);font-weight:700;}
.vbx-syl-pill small{font-size:.68rem;opacity:.72;font-weight:400;}
.vbx-strip-wrap{margin:.4rem 0 1rem 0;}
.vbx-strip-label{font-family:'Source Serif 4',Georgia,serif;font-size:1.16rem;font-weight:600;margin-bottom:.5rem;}
.vbx-strip{display:flex;flex-wrap:wrap;gap:10px;}
.vbx-tile{position:relative;min-width:96px;padding:0 8px;height:122px;border:1.5px solid var(--line);border-radius:14px;
overflow:hidden;text-align:center;background:var(--wash);}
.vbx-tile .fill{position:absolute;left:0;right:0;bottom:0;background:rgba(128,128,128,.18);}
.vbx-tile.top{border-color:var(--stress);border-width:2px;box-shadow:0 3px 12px rgba(216,22,16,.14);}
.vbx-tile.top .fill{background:var(--stress-soft);}
.vbx-tile .txt{position:relative;padding-top:10px;}
.vbx-tile .syl{font-family:'Source Serif 4',Georgia,serif;font-size:1.18rem;font-weight:700;line-height:1.15;margin-bottom:2px;}
.vbx-tile .pct{font-size:1.35rem;font-weight:700;line-height:1.1;}
.vbx-tile .sub{font-size:.78rem;opacity:.76;margin-top:3px;}
.vbx-tile .tag{position:absolute;left:0;right:0;bottom:6px;font-size:.74rem;font-weight:700;color:var(--primary);}
.vbx-tile.dim{background:var(--wash);border-style:dashed;}
.vbx-legend{display:flex;gap:18px;flex-wrap:wrap;font-size:.9rem;opacity:.82;margin:.2rem 0 1rem 0;}
.vbx-legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px;}
.vbx-note{border-left:4px solid var(--line);background:var(--wash);padding:.75rem 1rem;border-radius:8px;margin:.6rem 0 1rem 0;}
.vbx-note b{display:block;margin-bottom:.15rem;}
.vbx-note.warn{border-left-color:#94A3B8;background:var(--wash);}
.vbx-note.ok{border-left-color:#1C9C63;background:rgba(28,156,99,.10);}
.vbx-note.err{border-left-color:var(--primary);background:rgba(216,22,16,.10);}
.vbx-chip{display:inline-block;padding:.24rem .75rem;border-radius:999px;font-size:.95rem;margin:0 .38rem .45rem 0;
border:1.5px solid var(--line);background:var(--wash);}
.vbx-chip.local{border-color:var(--local);background:var(--local-soft);border-width:2px;font-weight:600;}
.vbx-chip.remote{border-color:var(--remote);}
.vbx-chip small{opacity:.72;margin-left:.38rem;font-weight:400;}
.vbx-step{display:flex;gap:14px;align-items:flex-start;margin:1.3rem 0 .6rem 0;}
.vbx-step .n{flex:0 0 32px;height:32px;border-radius:50%;background:var(--primary);color:#fff;font-weight:700;
display:flex;align-items:center;justify-content:center;}
.vbx-step .t{font-family:'Source Serif 4',Georgia,serif;font-size:1.25rem;font-weight:600;line-height:1.2;}
.vbx-step .h{opacity:.74;font-size:.96rem;margin-top:2px;}
.vbx-headline{font-family:'Source Serif 4',Georgia,serif;font-size:1.55rem;font-weight:600;line-height:1.3;margin:.2rem 0 .35rem 0;}
.vbx-sub{opacity:.76;margin-bottom:.8rem;}
.vbx-status{display:flex;gap:10px;align-items:flex-start;margin:.35rem 0;font-size:.92rem;line-height:1.35;}
.vbx-status i{flex:0 0 10px;height:10px;border-radius:50%;margin-top:5px;}
.vbx-status i.ok{background:#1C9C63;} .vbx-status i.warn{background:#94A3B8;} .vbx-status i.off{background:#64748B;}
.vbx-power{max-width:860px;display:grid;grid-template-columns:minmax(110px,170px) 1fr 190px;gap:10px;align-items:center;margin:.35rem 0;}
.vbx-power .w{font-weight:600;overflow:hidden;text-overflow:ellipsis;}
.vbx-power .bar{height:14px;background:var(--wash);border-radius:7px;overflow:hidden;}
.vbx-power .bar span{display:block;height:100%;border-radius:7px;}
.vbx-power .v{font-size:.92rem;opacity:.75;}
.vbx-badge{display:inline-block;background:var(--wash-hi);color:var(--primary);font-size:.78rem;font-weight:700;
padding:1px 8px;border-radius:999px;margin-left:6px;}
.vbx-path{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:.4rem 0 .9rem 0;}
.vbx-path .node{border:1.5px solid var(--line);border-radius:12px;padding:.45rem .8rem;background:var(--wash);}
.vbx-path .node small{display:block;opacity:.72;font-size:.78rem;}
.vbx-path .sep{opacity:.6;font-size:1.2rem;}
.vbx-verdict{border:1px solid var(--line);border-left:4px solid var(--primary);border-radius:14px;padding:1rem 1.25rem;margin:.6rem 0 1rem 0;background:var(--wash);}
.vbx-verdict .big{font-family:'Source Serif 4',Georgia,serif;font-size:1.32rem;font-weight:600;margin-bottom:.2rem;}
.vbx-meanings{margin:.2rem 0 .8rem 0;padding-left:1.3rem;}
.vbx-meanings li{margin:.25rem 0;}
.vbx-pos{display:inline-block;font-size:.82rem;font-weight:600;text-transform:uppercase;letter-spacing:.04em;
padding:.16rem .6rem;border-radius:999px;background:var(--wash-hi);border:1px solid var(--line);margin:.3rem 0 .45rem 0;}
.vbx-meaning-card{border:1px solid var(--line);border-radius:12px;padding:.75rem 1rem;margin:.4rem 0;background:var(--wash);}
.vbx-meaning-card .m-ex{font-style:italic;opacity:.78;margin-top:.25rem;font-size:.94rem;}
.vbx-meaning-card .m-syn{opacity:.8;margin-top:.2rem;font-size:.9rem;}
.vbx-puzzle{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:.5rem 0 1rem 0;}
.vbx-piece{border:1.5px solid var(--local);background:var(--local-soft);border-radius:12px;padding:.45rem .85rem;text-align:center;}
.vbx-piece.aff{border-color:var(--line);background:var(--wash-hi);color:var(--primary);}
.vbx-piece b{display:block;font-size:1.05rem;}
.vbx-piece small{display:block;font-size:.8rem;opacity:.78;}
.vbx-svg-box{border:1px solid var(--line);border-radius:16px;padding:.75rem;background:var(--wash);margin:.5rem 0 1rem 0;overflow-x:auto;-webkit-overflow-scrolling:touch;}
.vbx-svg-box svg{display:block;max-width:100%;height:auto;margin:0 auto;}
@keyframes vbxStripes{0%{background-position:0 0;}100%{background-position:40px 0;}}
@keyframes wkSheen{0%{transform:translateX(-120%);}100%{transform:translateX(220%);}}
@keyframes wkBarGlide{from{width:var(--from,0%);}to{width:var(--to,0%);}}
@keyframes wkFloat{0%,100%{transform:translateY(0) scale(1);}50%{transform:translateY(-10px) scale(1.03);}}
@keyframes wkRing{0%{transform:scale(.75);opacity:.5;}80%,100%{transform:scale(1.55);opacity:0;}}
@keyframes wkOrbDance{0%,100%{transform:translateY(0) scaleY(.55);}50%{transform:translateY(-8px) scaleY(1.25);}}
.vbx-prog{border:1px solid var(--line);border-radius:14px;padding:.85rem 1.05rem;background:var(--wash);margin:.6rem 0 1rem 0;}
.vbx-prog-top{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:.45rem;gap:12px;}
.vbx-prog-lbl{font-weight:600;font-size:.98rem;}
.vbx-prog-pct{font-family:'Source Serif 4',Georgia,serif;font-weight:700;font-size:1.15rem;color:var(--primary);}
.vbx-prog-track{height:10px;border-radius:999px;background:var(--wash-hi);overflow:hidden;border:1px solid var(--line);}
.vbx-prog-fill{position:relative;overflow:hidden;height:100%;border-radius:999px;transition:width .3s cubic-bezier(.22,1,.36,1);
background:linear-gradient(90deg,#141417 0%,#A8100B 45%,#D81610 100%);}
.vbx-prog-fill::after{content:"";position:absolute;inset:0;width:45%;
background:linear-gradient(90deg,transparent 0%,rgba(255,255,255,.35) 50%,transparent 100%);
animation:wkSheen 1.25s ease-in-out infinite;}
.vbx-prog-det{font-size:.86rem;opacity:.75;margin-top:.35rem;}
.vbx-boot{position:relative;overflow:hidden;width:min(540px,calc(100vw - 1.5rem));margin:clamp(1rem,5vh,2.2rem) auto 0 auto;
padding:clamp(1.3rem,4vw,2rem) clamp(1rem,4vw,2rem) 1rem clamp(1rem,4vw,2rem);border:1px solid var(--line);border-bottom:none;
border-radius:26px 26px 0 0;text-align:center;background:var(--wash);}
.vbx-boot-barwrap{width:min(540px,calc(100vw - 1.5rem));margin:0 auto clamp(1rem,5vh,2.2rem) auto;
padding:.25rem clamp(1rem,4vw,2rem) clamp(1.3rem,4vw,2rem) clamp(1rem,4vw,2rem);border:1px solid var(--line);border-top:none;
border-radius:0 0 26px 26px;text-align:center;background:var(--wash);box-shadow:0 16px 36px rgba(0,0,0,.10);}
.vbx-boot-card{position:relative;overflow:hidden;width:min(540px,calc(100vw - 1.5rem));margin:clamp(1rem,6vh,2.5rem) auto;
padding:clamp(1.4rem,4vw,2.2rem) clamp(1rem,4vw,2rem);border:1px solid var(--line);border-radius:26px;text-align:center;background:var(--wash);
box-shadow:0 16px 36px rgba(0,0,0,.10);}
.vbx-boot-stage{position:relative;z-index:1;display:flex;flex-direction:column;align-items:center;}
.vbx-boot-emblem{position:relative;display:inline-flex;align-items:center;justify-content:center;padding:12px;cursor:pointer;}
.vbx-boot-pulse{position:absolute;width:150px;height:150px;border-radius:50%;border:2px solid rgba(216,22,16,.45);pointer-events:none;
animation:wkRing 2.1s cubic-bezier(.16,1,.3,1) infinite;}
.vbx-boot-pulse.p2{animation-delay:.9s;}
.vbx-boot-img{position:relative;z-index:1;width:clamp(132px,36vw,172px);height:auto;display:block;cursor:pointer;user-select:none;
animation:wkFloat 2.3s ease-in-out infinite;
filter:drop-shadow(0 0 3px rgba(255,255,255,.9)) drop-shadow(0 8px 18px rgba(216,22,16,.24));
transition:transform .22s cubic-bezier(.34,1.56,.64,1),filter .22s ease;}
.vbx-boot-emblem:hover .vbx-boot-img{animation-play-state:paused;transform:translateY(-10px) scale(1.1);
filter:drop-shadow(0 0 4px rgba(255,255,255,.95)) drop-shadow(0 12px 26px rgba(216,22,16,.45));}
.vbx-boot-emblem:active .vbx-boot-img{transform:scale(.92);}
.vbx-boot-wordmark{font-family:'Source Serif 4',Georgia,serif;font-size:2.35rem;font-weight:700;letter-spacing:-0.03em;margin:.1rem 0 .25rem 0;line-height:1;}
.vbx-boot-wordmark b{color:#D81610;}
.vbx-boot-eq{display:flex;justify-content:center;align-items:center;gap:14px;height:44px;margin:.55rem 0 .35rem 0;}
.vbx-orb{width:13px;height:28px;border-radius:999px;cursor:pointer;outline:none;border:none;
background:#D81610;box-shadow:0 3px 10px rgba(216,22,16,.28);
transition:transform .2s cubic-bezier(.34,1.56,.64,1),background .2s ease,box-shadow .2s ease;
animation:wkOrbDance 1.05s ease-in-out infinite;}
.vbx-orb.ink{background:currentColor;box-shadow:0 3px 10px rgba(128,128,128,.22);}
.vbx-orb:nth-child(2){animation-delay:.12s;height:36px;}
.vbx-orb:nth-child(3){animation-delay:.24s;height:42px;}
.vbx-orb:nth-child(4){animation-delay:.36s;height:36px;}
.vbx-orb:nth-child(5){animation-delay:.48s;height:28px;}
.vbx-orb:hover{animation-play-state:paused;transform:scale(1.38) translateY(-7px);background:#D81610;box-shadow:0 0 18px rgba(216,22,16,.65);}
.vbx-orb:focus{transform:scale(1.45) rotate(12deg);box-shadow:0 0 0 4px rgba(216,22,16,.24);}
.vbx-orb:active{transform:scale(.82);}
.vbx-boot-meter{width:100%;max-width:400px;margin:0 auto;}
.vbx-boot-pct-pill{display:inline-block;font-family:'Source Serif 4',Georgia,serif;font-size:1.55rem;font-weight:700;
color:var(--primary);letter-spacing:-0.02em;margin-bottom:.45rem;}
.vbx-boot-track{position:relative;height:10px;border-radius:999px;background:var(--wash-hi);overflow:hidden;border:1px solid var(--line);}
.vbx-boot-fill{position:relative;overflow:hidden;height:100%;border-radius:999px;
background:linear-gradient(90deg,#141417 0%,#9E100B 45%,#D81610 100%);
box-shadow:0 0 12px rgba(216,22,16,.45);
animation:wkBarGlide .45s cubic-bezier(.22,1,.36,1) forwards;}
.vbx-boot-fill::after{content:"";position:absolute;inset:0;width:45%;
background:linear-gradient(90deg,transparent 0%,rgba(255,255,255,.45) 50%,transparent 100%);
animation:wkSheen 1.1s ease-in-out infinite;}
.vbx-boot-fill::before{content:"";position:absolute;right:0;top:50%;width:8px;height:8px;transform:translateY(-50%);
border-radius:50%;background:var(--background-color, Canvas);box-shadow:0 0 8px var(--background-color, Canvas);}
.vbx-boot-stage-txt{font-size:.94rem;font-weight:600;opacity:.82;margin-top:.55rem;}
.vbx-boot-steps{display:grid;gap:.55rem;margin-top:.9rem;width:100%;max-width:440px;text-align:left;}
.vbx-boot-step{display:flex;align-items:center;gap:10px;padding:.48rem .75rem;border-radius:10px;
border:1px solid var(--line);background:var(--wash);font-size:.94rem;}
.vbx-boot-step.active{border-color:var(--primary);background:var(--primary-soft);font-weight:600;}
.vbx-boot-step.done{border-color:#1C9C63;background:rgba(28,156,99,.12);}
.vbx-boot-dot{width:10px;height:10px;border-radius:50%;flex:0 0 10px;background:var(--remote);}
.vbx-boot-step.active .vbx-boot-dot{background:var(--primary);box-shadow:0 0 0 4px var(--primary-soft);}
.vbx-boot-step.done .vbx-boot-dot{background:#1C9C63;}
.vbx-guide-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,180px),1fr));gap:10px;margin:.4rem 0 1rem 0;}
.vbx-guide-pill{border:1px solid var(--line);border-radius:12px;padding:.65rem .9rem;background:var(--wash);font-size:.92rem;}
.vbx-guide-pill b{display:block;font-size:.82rem;text-transform:uppercase;letter-spacing:.05em;color:var(--primary);margin-bottom:2px;}
.vbx-ack{display:grid;gap:6px;margin:.35rem 0 .75rem 0;}
.vbx-ack-item{border:1px solid var(--line);border-radius:10px;padding:.45rem .65rem;background:var(--wash);font-size:.83rem;line-height:1.35;}
.vbx-ack-item b{display:block;font-size:.85rem;font-weight:700;margin-bottom:1px;}
.vbx-ack-item span{opacity:.78;}
@media (max-width:768px){
input,select,textarea{font-size:16px!important;}
button{min-height:44px;}
.vbx-power{grid-template-columns:1fr;}
}
@media (max-width:640px){
button[data-baseweb="tab"]{padding:.62rem .82rem;font-size:.92rem;}
.vbx-tile{min-width:70px;flex:1 1 70px;max-width:112px;height:108px;}
.vbx-eq{gap:7px;padding:.7rem .85rem;}
.vbx-eq .eq-part,.vbx-eq .eq-aff{font-size:.95rem;padding:.3rem .65rem;}
.vbx-step{gap:10px;}
}
"""


def esc(x) -> str:
    return _html.escape(str(x), quote=True)


def logo_html(width: int = 54, cls: str = "vbx-brand-mark", full: bool = False) -> str:
    """Bulletproof inline PNG <img> of the official WordKin logo (never stripped by Markdown DOMPurify)."""
    uri = _png_data_uri("wordkin_logo.png" if full else "wordkin_mark.png")
    if uri:
        c_attr = f' class="{esc(cls)}"' if cls else ""
        return f'<img{c_attr} src="{uri}" width="{int(width)}" alt="WordKin" />'
    return logo_svg(animated=False, mark_only=not full, cls=cls)


def logo_svg(animated: bool = False, mark_only: bool = False, cls: str = "") -> str:
    """Crisp vector WordKin logo using its crimson (#D81610), ink (currentColor), and transparent-cutout geometry."""
    vb = "360 220 780 780" if mark_only else "315 190 870 1045"
    wave_cls = ' class="wk-wave"' if animated else ""
    word_cls = ' class="wk-word"' if animated else ""
    rings = ""
    if animated:
        rings = (
            '<circle class="wk-ring wk-ring-1" cx="463.14" cy="330.84" r="76" fill="none" stroke="#D81610" stroke-width="10"/>'
            '<circle class="wk-ring wk-ring-2" cx="750" cy="427.58" r="76" fill="none" stroke="#D81610" stroke-width="10"/>'
            '<circle class="wk-ring wk-ring-3" cx="1036.86" cy="544" r="76" fill="none" stroke="#D81610" stroke-width="10"/>'
        )
    c1_cls = ' class="wk-node wk-node-1"' if animated else ""
    c2_cls = ' class="wk-node wk-node-2"' if animated else ""
    c3_cls = ' class="wk-node wk-node-3"' if animated else ""
    arch_cls = ' class="wk-node wk-node-2"' if animated else ""

    w_path = (
        "M 660.52 216.70 C 689.18 222.29 717.38 246.90 719.55 283.94 "
        "C 721.48 316.69 701.64 345.82 671.39 356.60 C 663.52 359.39 655.41 360.63 647.04 360.75 "
        "C 635.10 360.93 623.61 363.45 613.21 369.51 C 591.05 382.48 578.53 401.59 576.77 427.49 "
        "C 576.30 434.46 575.94 441.55 574.36 448.31 C 566.08 483.62 534.12 505.03 501.63 504.04 "
        "C 465.30 502.93 434.75 474.44 431.78 438.21 C 431.43 433.76 431.14 429.31 430.80 424.88 "
        "C 428.18 390.76 400.23 365.57 372.32 361.96 C 368.00 361.40 363.66 361.01 359.33 360.76 "
        "C 347.48 360.97 336.09 363.50 325.79 369.53 C 303.62 382.50 291.10 401.61 289.33 427.51 "
        "C 288.86 434.47 288.51 441.57 286.93 448.33 C 278.63 483.62 246.67 505.03 214.18 504.04 "
        "C 177.86 502.93 147.30 474.44 144.33 438.21 C 143.97 433.76 143.69 429.31 143.36 424.88 "
        "C 140.73 390.76 112.78 365.57 84.87 361.96 C 79.84 361.31 74.75 360.88 69.68 360.63 "
        "C 38.15 359.17 11.21 337.41 3.05 306.86 C 0.96 299.07 0.66 291.14 0.66 283.18 "
        "C 0.66 254.02 0.46 147.64 0.30 74.14 C 0.23 33.78 33.10 1.10 73.47 1.44 "
        "C 113.25 1.76 145.36 34.06 145.44 73.84 C 145.59 146.88 145.83 253.36 145.91 282.45 "
        "C 145.91 289.12 146.02 295.93 147.34 302.41 C 153.83 334.88 182.40 358.34 215.30 358.70 "
        "C 249.09 359.05 278.00 336.47 285.28 303.72 C 286.52 298.16 286.65 292.36 287.27 286.68 "
        "C 287.63 283.30 287.70 279.86 288.13 276.50 C 288.09 240.28 287.93 142.84 287.77 74.12 "
        "C 287.70 33.76 320.57 1.08 360.94 1.42 C 400.71 1.74 432.83 34.04 432.91 73.82 "
        "C 433.06 146.86 433.30 253.34 433.38 282.43 C 433.38 289.10 433.49 295.91 434.80 302.39 "
        "C 441.30 334.86 469.87 358.32 502.77 358.68 C 536.56 359.04 565.46 336.46 572.75 303.70 "
        "C 573.98 298.14 574.12 292.34 574.74 286.66 C 575.21 282.23 575.19 277.70 576.14 273.39 "
        "C 585.89 229.00 627.91 210.30 660.57 216.68 Z"
    )
    wordmark = ""
    if not mark_only:
        wordmark = (
            f'<g{word_cls}>'
            '<text x="748" y="1175" text-anchor="middle" '
            'font-family="Source Serif 4, Georgia, serif" font-size="182" font-weight="700" letter-spacing="-4">'
            '<tspan fill="currentColor">Word</tspan><tspan fill="#D81610">Kin</tspan></text>'
            '</g>'
        )
    c_attr = f' class="{esc(cls)}"' if cls else ""
    return (
        f'<svg{c_attr} viewBox="{vb}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="WordKin">'
        '<defs><mask id="wkMidCut" maskUnits="userSpaceOnUse">'
        '<rect x="300" y="200" width="900" height="900" fill="#ffffff"/>'
        '<rect x="668" y="404" width="162" height="221" rx="22" fill="#000000"/>'
        '</mask></defs>'
        f'<g{wave_cls} mask="url(#wkMidCut)">'
        f'<path transform="translate(389,470)" fill="#D81610" d="{w_path}"/>'
        '</g>'
        f'{rings}'
        f'<circle{c1_cls} cx="463.14" cy="330.84" r="73.82" fill="#D81610"/>'
        f'<g{c2_cls}>'
        '<circle cx="750" cy="427.58" r="73.82" fill="#D81610"/>'
        '</g>'
        f'<path{arch_cls} fill="#D81610" d="M 822.18 625.89 C 822.18 585.62 789.14 551.95 749.61 551.95 '
        'C 710.08 551.95 677.04 585.62 677.04 625.89 Z"/>'
        f'<circle{c3_cls} cx="1036.86" cy="544" r="73.82" fill="#D81610"/>'
        f'{wordmark}</svg>'
    )


def hero(title: str, tagline: str, strip_html: str = "") -> str:
    brand_mark = logo_html(width=54, cls="vbx-brand-mark", full=False)
    if title == "WordKin":
        heading = '<h1>Word<b>Kin</b></h1>'
    else:
        heading = f'<h1>{esc(title)}</h1>'
    return (
        f'<div class="vbx-hero"><div class="vbx-brand">{brand_mark}'
        f'<div>{heading}<p>{esc(tagline)}</p></div></div>{strip_html}</div>'
    )


def kpi_row(items: Sequence[tuple]) -> str:
    """items: (value, label)."""
    cards = "".join(
        f'<div class="vbx-kpi"><div class="kval">{esc(v)}</div><div class="klbl">{esc(lbl)}</div></div>'
        for v, lbl in items
    )
    return f'<div class="vbx-kpi-grid">{cards}</div>'


def feature_cards(items: Sequence[tuple]) -> str:
    """items: (badge, title, desc)."""
    cards = "".join(
        f'<div class="vbx-card"><div class="cicon">{esc(ic)}</div>'
        f'<div class="ctitle">{esc(t)}</div><div class="cdesc">{esc(d)}</div></div>'
        for ic, t, d in items
    )
    return f'<div class="vbx-card-grid">{cards}</div>'


def word_equation(base: str, affix: str, combined: str, syl_parts: Optional[Sequence[str]] = None,
                  stress_idx: Optional[int] = None, prefix: str = "", second_word: str = "") -> str:
    """Visual equation: [prefix- +] base [+ -affix | + word2] = combined (with stressed highlight)."""
    pills = ""
    if syl_parts:
        items = []
        for i, s in enumerate(syl_parts, 1):
            hit = (i == stress_idx)
            cls = "vbx-syl-pill hit" if hit else "vbx-syl-pill"
            txt = s.upper() if hit else s
            items.append(f'<span class="{cls}"><span>{esc(txt)}</span><small>syl {i}</small></span>')
        pills = "".join(items)
    tokens = []
    if prefix:
        tokens.append(f'<span class="eq-aff">{esc(prefix)}-</span><span class="eq-op">+</span>')
    tokens.append(f'<span class="eq-part">{esc(base)}</span>')
    if second_word:
        tokens.append(f'<span class="eq-op">+</span><span class="eq-part">{esc(second_word)}</span>')
    elif affix:
        tokens.append(f'<span class="eq-op">+</span><span class="eq-aff">-{esc(affix)}</span>')
    return (
        f'<div class="vbx-eq">'
        f'{"".join(tokens)}'
        f'<span class="eq-op">=</span>'
        f'<div class="vbx-eq-res eq-res"><span class="eq-word">{esc(combined)}</span>{pills}</div>'
        f'</div>'
    )


def legend() -> str:
    return ('<div class="vbx-legend">'
            '<span><i style="background:var(--local)"></i>starting word (base)</span>'
            '<span><i style="background:var(--remote)"></i>related word</span>'
            '<span><i style="background:var(--stress)"></i>stressed syllable</span></div>')


def stress_strip(label: str, probs: Dict[int, float], n_syllables: int, top: Optional[int],
                 syllables: Optional[Sequence[str]] = None) -> str:
    """One tile per syllable; shows syllable chunk, probability fill, and winner tag."""
    tiles = []
    for k in range(1, max(1, n_syllables) + 1):
        p = probs.get(k)
        chunk = syllables[k - 1] if (syllables and k - 1 < len(syllables)) else ""
        if p is None:
            syl_html = f'<div class="syl">{esc(chunk)}</div>' if chunk else ""
            tiles.append(f'<div class="vbx-tile dim"><div class="txt">{syl_html}<div class="pct">-</div>'
                         f'<div class="sub">syllable {k}</div></div></div>')
            continue
        cls = "vbx-tile top" if k == top else "vbx-tile"
        tag = '<div class="tag">most likely</div>' if k == top else ""
        syl_disp = chunk.upper() if (chunk and k == top) else chunk
        syl_html = f'<div class="syl">{esc(syl_disp)}</div>' if chunk else ""
        tiles.append(f'<div class="{cls}"><div class="fill" style="height:{p * 100:.0f}%"></div>'
                     f'<div class="txt">{syl_html}<div class="pct">{p:.0%}</div>'
                     f'<div class="sub">syllable {k}</div></div>{tag}</div>')
    return (f'<div class="vbx-strip-wrap"><div class="vbx-strip-label">{esc(label)}</div>'
            f'<div class="vbx-strip">{"".join(tiles)}</div></div>')


def stress_pattern(digits: Sequence[int], label: str = "",
                   syllables: Optional[Sequence[str]] = None) -> str:
    """Tiles for a known pronunciation: 1 = main stress, 2 = secondary, 0 = none."""
    names = {1: "LOUDEST", 2: "medium", 0: "soft"}
    tiles = []
    for k, d in enumerate(digits, 1):
        h = {1: 100, 2: 48, 0: 12}.get(d, 0)
        cls = "vbx-tile top" if d == 1 else "vbx-tile"
        tag = '<div class="tag">stressed</div>' if d == 1 else ""
        chunk = syllables[k - 1] if (syllables and k - 1 < len(syllables)) else ""
        syl_disp = chunk.upper() if (chunk and d == 1) else chunk
        syl_html = f'<div class="syl">{esc(syl_disp)}</div>' if chunk else ""
        pct_or_idx = f"syl {k}" if chunk else str(k)
        tiles.append(f'<div class="{cls}"><div class="fill" style="height:{h}%"></div>'
                     f'<div class="txt">{syl_html}<div class="pct">{pct_or_idx}</div>'
                     f'<div class="sub">{names.get(d, "?")}</div></div>{tag}</div>')
    head = f'<div class="vbx-strip-label">{esc(label)}</div>' if label else ""
    return f'<div class="vbx-strip-wrap">{head}<div class="vbx-strip">{"".join(tiles)}</div></div>'


def stress_wave_svg(digits: Sequence[int], word: str = "",
                    syllables: Optional[Sequence[str]] = None) -> str:
    """Clean SVG rhythm/stress contour diagram with gradient fill and syllable labels."""
    if not digits:
        return ""
    n = len(digits)
    w = max(380, min(780, n * 108 + 90))
    h = 152
    pad_x = 58
    step_x = (w - 2 * pad_x) / max(1, n - 1) if n > 1 else 0
    xs = [w / 2] if n == 1 else [pad_x + i * step_x for i in range(n)]
    ys = [{1: 36, 2: 72, 0: 102}.get(d, 102) for d in digits]

    path_d = f"M {xs[0]:.1f} {ys[0]:.1f}"
    for i in range(1, n):
        cx = (xs[i - 1] + xs[i]) / 2
        path_d += f" C {cx:.1f} {ys[i - 1]:.1f}, {cx:.1f} {ys[i]:.1f}, {xs[i]:.1f} {ys[i]:.1f}"
    area_d = path_d + f" L {xs[-1]:.1f} 116 L {xs[0]:.1f} 116 Z"

    nodes = []
    for i, (x, y, d) in enumerate(zip(xs, ys, digits), 1):
        r = 16 if d == 1 else (12 if d == 2 else 9)
        fill = "#D81610" if d == 1 else ("#475569" if d == 2 else "#8793AD")
        chunk = syllables[i - 1] if (syllables and i - 1 < len(syllables)) else f"syl {i}"
        lbl = chunk.upper() if d == 1 else chunk
        glow = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22" fill="rgba(216,22,16,0.16)"/>' if d == 1 else ""
        nodes.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="116" stroke="rgba(128,128,128,0.32)" stroke-dasharray="3 3"/>'
            f'{glow}<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>'
            f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" fill="#ffffff" font-size="11" font-weight="700">{i}</text>'
            f'<text x="{x:.1f}" y="136" text-anchor="middle" fill="currentColor" opacity="0.9" font-size="13" font-weight="{"700" if d == 1 else "600"}">{esc(lbl)}</text>'
        )
    title = f'<text x="14" y="18" fill="currentColor" opacity="0.72" font-size="12" font-weight="600">Syllable Rhythm Curve — {esc(word)}</text>' if word else ""
    defs = ('<defs><linearGradient id="waveGrad" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0%" stop-color="#D81610" stop-opacity="0.16"/>'
            '<stop offset="100%" stop-color="#D81610" stop-opacity="0.01"/>'
            '</linearGradient></defs>')
    svg = (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{defs}{title}'
           f'<path d="{area_d}" fill="url(#waveGrad)"/>'
           f'<path d="{path_d}" fill="none" stroke="#D81610" stroke-width="2.5" stroke-linecap="round"/>'
           f'{"".join(nodes)}</svg>')
    return f'<div class="vbx-svg-box">{svg}</div>'


def morpheme_blocks(parts: Sequence[dict], result_word: str = "") -> str:
    """Visual puzzle-piece blocks showing word parts and their meanings."""
    if not parts:
        return ""
    blocks = []
    for i, p in enumerate(parts):
        if i:
            blocks.append('<span style="font-size:1.3rem;opacity:.65;font-weight:700;">+</span>')
        txt = p.get("text", "")
        is_aff = txt.startswith("-") or txt.endswith("-")
        cls = "vbx-piece aff" if is_aff else "vbx-piece"
        meaning = p.get("meaning") or p.get("gloss") or "word part"
        blocks.append(f'<div class="{cls}"><b>{esc(txt)}</b><small>{esc(meaning)}</small></div>')
    if result_word:
        blocks.append('<span style="font-size:1.3rem;opacity:.65;font-weight:700;">=</span>')
        blocks.append(f'<div class="vbx-piece" style="border-color:var(--stress);background:var(--stress-soft);">'
                      f'<b>{esc(result_word)}</b><small>combined word</small></div>')
    return f'<div class="vbx-puzzle">{"".join(blocks)}</div>'


def voting_graph_svg(target_label: str, top_syl: int, voters: Sequence[dict],
                     target_word: str = "", stress_syl_text: str = "") -> str:
    """Crisp, theme-agnostic SVG diagram showing relatives voting on the new word."""
    items = list(voters)[:10]
    n = len(items)
    w = 800
    h = max(250, n * 44 + 64)
    tx, ty = 590, h / 2

    edges, nodes = [], []
    for i, v in enumerate(items):
        y = 38 + i * ((h - 76) / max(1, n - 1)) if n > 1 else h / 2
        x = 135
        is_local = v.get("kind") == "local"
        matches = (v.get("value") == top_syl)
        stroke = "#14A39B" if is_local else ("#D81610" if matches else "#7C89A6")
        sw = max(1.6, min(5.2, 1.5 + float(v.get("weight", 0.6)) * 2.1))
        mx = (x + 100 + tx - 110) / 2
        edges.append(
            f'<path d="M {x + 100} {y:.1f} C {mx:.1f} {y:.1f}, {mx:.1f} {ty:.1f}, {tx - 115} {ty:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" opacity="0.72" marker-end="url(#vbxArrow)"/>'
        )
        pill_fill = "rgba(20,163,155,0.16)" if is_local else "rgba(128,128,128,0.12)"
        role = "BASE" if is_local else "COUSIN"
        nodes.append(
            f'<rect x="16" y="{y - 17:.1f}" width="220" height="34" rx="17" fill="{pill_fill}" stroke="{stroke}" stroke-width="1.8"/>'
            f'<text x="30" y="{y + 4:.1f}" fill="currentColor" font-size="13" font-weight="600">{esc(v["word"][:15])}</text>'
            f'<text x="224" y="{y + 4:.1f}" text-anchor="end" fill="{stroke}" font-size="11" font-weight="700">{role} · syl {esc(v.get("value", "?"))}</text>'
        )

    main_title = target_word or target_label
    sub_eq = target_label if target_word and target_word != target_label else ""
    syl_note = f"Syl {top_syl}: {stress_syl_text.upper()}" if stress_syl_text else f"Likely: Syllable {top_syl}"
    target_box = (
        f'<rect x="{tx - 110}" y="{ty - 44:.1f}" width="220" height="88" rx="20" '
        f'fill="rgba(216,22,16,0.10)" stroke="#D81610" stroke-width="2.2"/>'
        f'<text x="{tx}" y="{ty - 12:.1f}" text-anchor="middle" fill="currentColor" font-size="16" font-weight="700">{esc(main_title[:21])}</text>'
        f'<text x="{tx}" y="{ty + 8:.1f}" text-anchor="middle" fill="currentColor" opacity="0.7" font-size="11.5">{esc(sub_eq[:26])}</text>'
        f'<text x="{tx}" y="{ty + 28:.1f}" text-anchor="middle" fill="#D81610" font-size="13" font-weight="700">{esc(syl_note)}</text>'
    )
    defs = ('<defs><marker id="vbxArrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
            '<path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="rgba(128,128,128,0.6)"/></marker></defs>')
    svg = (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
           f'{defs}{"".join(edges)}{"".join(nodes)}{target_box}</svg>')
    return f'<div class="vbx-svg-box">{svg}</div>'


def counterfactual_family_graph_svg(
    target_word: str,
    cf_report: dict,
    *,
    syl_parts: Sequence[str] = (),
) -> str:
    """Theme-agnostic SVG visualizing baseline vs counterfactual lexical family explanations."""
    locs = list(cf_report.get("local_bases") or [])
    impacts = list(cf_report.get("impacts") or [])[:9]
    nodes_in = [dict(x, kind="local", delta_p_winner=0.0, flips=False, removed=False) for x in locs] + impacts
    n = len(nodes_in)
    if n == 0:
        return ""
    w = 820
    h = max(270, n * 48 + 70)
    tx, ty = 625, h / 2

    b_top = cf_report.get("baseline_top", 1)
    c_top = cf_report.get("cf_top", b_top)
    b_probs = cf_report.get("baseline_probs") or {}
    c_probs = cf_report.get("cf_probs") or {}
    b_p = float(b_probs.get(b_top, 0.0))
    c_p = float(c_probs.get(c_top, 0.0))

    edges, nodes = [], []
    for i, item in enumerate(nodes_in):
        y = 40 + i * ((h - 80) / max(1, n - 1)) if n > 1 else h / 2
        is_local = item.get("kind") == "local"
        removed = bool(item.get("removed"))
        rel_type = str(item.get("rel_type", "unspecified"))
        source = str(item.get("source", "unknown"))
        flips = bool(item.get("flips"))
        dp = float(item.get("delta_p_winner", 0.0))

        if is_local:
            stroke = "#14A39B"
            dash = ""
            op = "0.85"
            tag = "LOCAL BASE"
        elif removed:
            stroke = "#D81610"
            dash = ' stroke-dasharray="5 5"'
            op = "0.35"
            tag = "REMOVED"
        else:
            if rel_type == "morphological":
                stroke = "#2563EB" if not flips else "#D81610"
                dash = ""
            elif rel_type == "related-term":
                stroke = "#7C89A6"
                dash = ' stroke-dasharray="7 4"'
            else:
                stroke = "#94A3B8"
                dash = ' stroke-dasharray="2 4"'
            op = "0.78"
            src_short = {"wiktionary": "Wikt", "morphynet": "Morphy", "celex": "CELEX", "verified": "Verified", "spelling": "Spell"}.get(source, source[:6])
            rel_short = "morph" if rel_type == "morphological" else ("rel" if rel_type == "related-term" else "orth")
            tag = f"{src_short}·{rel_short}"

        sw = 1.6 if removed else max(1.6, min(4.8, 1.5 + float(item.get("weight", 0.5)) * 1.9))
        x_end = tx - 140
        mx = (290 + x_end) / 2
        edges.append(
            f'<path d="M 290 {y:.1f} C {mx:.1f} {y:.1f}, {mx:.1f} {ty:.1f}, {x_end} {ty:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" opacity="{op}"{dash}/>'
        )

        # Causal delta badge on the edge
        if not is_local and (flips or abs(dp) >= 0.01):
            bx, by = mx + 8, (y + ty) / 2 - 4
            b_txt = f"FLIPS -> {item.get('without_top')}" if flips else f"ΔP {(-dp):+.0%}"
            b_col = "#D81610" if flips else ("#D81610" if removed else stroke)
            edges.append(
                f'<text x="{bx:.1f}" y="{by:.1f}" text-anchor="middle" fill="{b_col}" '
                f'font-size="10.5" font-weight="700" opacity="0.9">{esc(b_txt)}</text>'
            )

        fill = "rgba(20,163,155,0.16)" if is_local else ("rgba(216,22,16,0.08)" if removed else "rgba(128,128,128,0.10)")
        nodes.append(
            f'<rect x="14" y="{y - 18:.1f}" width="276" height="36" rx="18" fill="{fill}" stroke="{stroke}" stroke-width="1.6" opacity="{("0.55" if removed else "1")}"/>'
            f'<text x="28" y="{y + 4:.1f}" fill="currentColor" font-size="13" font-weight="600" '
            f'text-decoration="{("line-through" if removed else "none")}">{esc(str(item["word"])[:16])}</text>'
            f'<text x="278" y="{y + 4:.1f}" text-anchor="end" fill="{stroke}" font-size="10.5" font-weight="700">'
            f'{esc(tag)} · syl {esc(item.get("value", "?"))}</text>'
        )

    b_chunk = syl_parts[b_top - 1].upper() if 1 <= b_top <= len(syl_parts) else f"Syl {b_top}"
    c_chunk = syl_parts[c_top - 1].upper() if 1 <= c_top <= len(syl_parts) else f"Syl {c_top}"
    changed = bool(cf_report.get("excluded"))
    cf_line = (
        f"CF: Syl {c_top} {c_chunk} ({c_p:.0%})"
        if changed else
        f"Local-only -> Syl {cf_report.get('local_only_top', b_top)}"
    )
    cf_col = "#D81610" if (changed and c_top != b_top) else "#14A39B"
    target_box = (
        f'<rect x="{tx - 135}" y="{ty - 50:.1f}" width="270" height="100" rx="20" '
        f'fill="rgba(20,163,155,0.08)" stroke="{cf_col}" stroke-width="2.2"/>'
        f'<text x="{tx}" y="{ty - 20:.1f}" text-anchor="middle" fill="currentColor" font-size="16" font-weight="700">{esc(target_word[:22])}</text>'
        f'<text x="{tx}" y="{ty + 4:.1f}" text-anchor="middle" fill="currentColor" opacity="0.88" font-size="12.5" font-weight="600">'
        f'Baseline: Syl {b_top} {esc(b_chunk)} ({b_p:.0%})</text>'
        f'<text x="{tx}" y="{ty + 27:.1f}" text-anchor="middle" fill="{cf_col}" font-size="12.5" font-weight="700">{esc(cf_line)}</text>'
    )
    svg = f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(edges)}{"".join(nodes)}{target_box}</svg>'
    return f'<div class="vbx-svg-box">{svg}</div>'


def family_hub_svg(center_word: str, relatives: Sequence[str]) -> str:
    """Radial hub diagram connecting a word to its closest family relatives."""
    rels = [r for r in relatives if r != center_word][:10]
    if not rels:
        return ""
    w, h = 680, 320
    cx, cy = w / 2, h / 2
    rx, ry = 235, 118
    lines, nodes = [], []
    orbit = f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="none" stroke="rgba(128,128,128,0.2)" stroke-dasharray="4 4"/>'
    for i, r in enumerate(rels):
        ang = (2 * math.pi * i) / len(rels) - math.pi / 2
        nx = cx + rx * math.cos(ang)
        ny = cy + ry * math.sin(ang)
        lines.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="rgba(128,128,128,0.42)" stroke-width="1.8"/>')
        nodes.append(
            f'<rect x="{nx - 64:.1f}" y="{ny - 15:.1f}" width="128" height="30" rx="15" fill="rgba(128,128,128,0.14)" stroke="#7C89A6" stroke-width="1.5"/>'
            f'<text x="{nx:.1f}" y="{ny + 4:.1f}" text-anchor="middle" fill="currentColor" font-size="12.5" font-weight="600">{esc(r[:15])}</text>'
        )
    hub = (
        f'<rect x="{cx - 80:.1f}" y="{cy - 24:.1f}" width="160" height="48" rx="24" fill="rgba(216,22,16,0.16)" stroke="#D81610" stroke-width="2.5"/>'
        f'<text x="{cx:.1f}" y="{cy + 5:.1f}" text-anchor="middle" fill="currentColor" font-size="15" font-weight="700">{esc(center_word[:16])}</text>'
    )
    svg = f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{orbit}{"".join(lines)}{"".join(nodes)}{hub}</svg>'
    return f'<div class="vbx-svg-box">{svg}</div>'


def note(kind: str, title: str, text: str = "") -> str:
    cls = {"info": "", "warn": " warn", "ok": " ok", "err": " err"}.get(kind, "")
    body = f"<span>{esc(text)}</span>" if text else ""
    return f'<div class="vbx-note{cls}"><b>{esc(title)}</b>{body}</div>'


def chips(items: Sequence[dict]) -> str:
    """items: {word, kind ('local'|'remote'), value (optional)}."""
    out = []
    for it in items:
        v = f'<small>stress {esc(it["value"])}</small>' if it.get("value") is not None else ""
        t = f'<small>{esc(it["tag"])}</small>' if it.get("tag") else ""
        out.append(f'<span class="vbx-chip {esc(it.get("kind", "remote"))}">{esc(it["word"])}{v}{t}</span>')
    return "".join(out)


def step(n: int, title: str, hint: str = "") -> str:
    h = f'<div class="h">{esc(hint)}</div>' if hint else ""
    return f'<div class="vbx-step"><div class="n">{n}</div><div><div class="t">{esc(title)}</div>{h}</div></div>'


def headline(text: str, sub: str = "") -> str:
    s = f'<div class="vbx-sub">{esc(sub)}</div>' if sub else ""
    return f'<div class="vbx-headline">{esc(text)}</div>{s}'


def status(items: Sequence[tuple]) -> str:
    """items: (state 'ok'|'warn'|'off', text)."""
    return "".join(f'<div class="vbx-status"><i class="{esc(s)}"></i><span>{esc(t)}</span></div>' for s, t in items)


def power_bars(rows: Sequence[dict]) -> str:
    """rows: word, shapley, flips_if_removed. Bar length = share of the decision."""
    out = []
    for r in rows:
        sh = float(r["shapley"])
        w = min(100.0, abs(sh) * 100)
        color = "var(--local)" if sh >= 0 else "var(--against)"
        txt = (f"{sh:+.0%} pushes toward the result" if sh >= 0 else f"{sh:+.0%} pushes against it")
        badge = '<span class="vbx-badge">decisive</span>' if r.get("flips_if_removed") else ""
        out.append(f'<div class="vbx-power"><div class="w">{esc(r["word"])}{badge}</div>'
                   f'<div class="bar"><span style="width:{w:.0f}%;background:{color}"></span></div>'
                   f'<div class="v">{esc(txt)}</div></div>')
    return "".join(out)


def origin_path(nodes: Sequence[dict]) -> str:
    """nodes: lang, word (oldest last is fine). Rendered left to right as given."""
    parts = []
    for i, n in enumerate(nodes):
        if i:
            parts.append('<span class="sep">&rsaquo;</span>')
        parts.append(f'<span class="node">{esc(n["word"])}<small>{esc(n["lang"])}</small></span>')
    return f'<div class="vbx-path">{"".join(parts)}</div>'


def verdict(big: str, small: str) -> str:
    return f'<div class="vbx-verdict"><div class="big">{esc(big)}</div><div class="vbx-sub">{esc(small)}</div></div>'


def meanings(senses: Sequence[str], pos: str = "", limit: int = 6) -> str:
    """Numbered list of meanings."""
    if not senses:
        return ""
    items = "".join(f"<li>{esc(m)}</li>" for m in list(senses)[:limit])
    p = f'<span class="vbx-pos">{esc(pos)}</span>' if pos else ""
    return f'{p}<ol class="vbx-meanings">{items}</ol>'


def progress_bar(frac: float, label: str, detail: str = "") -> str:
    """Animated real-percentage progress bar (frac in [0, 1])."""
    pct = max(0.0, min(100.0, float(frac) * 100.0))
    det = f'<div class="vbx-prog-det">{esc(detail)}</div>' if detail else ""
    return (
        f'<div class="vbx-prog">'
        f'<div class="vbx-prog-top"><span class="vbx-prog-lbl">{esc(label)}</span>'
        f'<span class="vbx-prog-pct">{pct:.0f}%</span></div>'
        f'<div class="vbx-prog-track"><div class="vbx-prog-fill" style="width:{pct:.1f}%"></div></div>'
        f'{det}</div>'
    )


def loading_stage_top() -> str:
    """Persistent top section of the animated loading card (never replaced mid-boot so animations run at 60fps)."""
    mark = logo_html(width=168, cls="vbx-boot-img", full=False)
    return (
        '<div class="vbx-boot"><div class="vbx-boot-stage">'
        '<div class="vbx-boot-emblem" tabindex="0">'
        '<span class="vbx-boot-pulse"></span><span class="vbx-boot-pulse p2"></span>'
        f'{mark}</div>'
        '<div class="vbx-boot-wordmark">Word<b>Kin</b></div>'
        '<div class="vbx-boot-eq">'
        '<span class="vbx-orb" tabindex="0"></span>'
        '<span class="vbx-orb ink" tabindex="0"></span>'
        '<span class="vbx-orb" tabindex="0"></span>'
        '<span class="vbx-orb ink" tabindex="0"></span>'
        '<span class="vbx-orb" tabindex="0"></span>'
        '</div></div></div>'
    )


def loading_stage_bar(frac: float, prev_frac: float = 0.0, stage: str = "", steps: Sequence[tuple] = (),
                      title: str = "", subtitle: str = "", standalone: bool = False) -> str:
    """Smoothly gliding progress bar section for the loading screen (--from -> --to)."""
    pct = max(0.0, min(100.0, float(frac) * 100.0))
    prev_pct = max(0.0, min(pct, float(prev_frac) * 100.0))
    meter = (
        f'<div class="vbx-boot-meter">'
        f'<div class="vbx-boot-pct-pill">{pct:.0f}%</div>'
        f'<div class="vbx-boot-track"><div class="vbx-boot-fill" '
        f'style="--from:{prev_pct:.1f}%;--to:{pct:.1f}%;width:{pct:.1f}%"></div></div>'
        f'</div>'
    )
    extra = ""
    if title:
        extra += f'<div class="vbx-boot-title">{esc(title)}</div>'
    if subtitle:
        extra += f'<div class="vbx-boot-sub">{esc(subtitle)}</div>'
    if stage:
        extra += f'<div class="vbx-boot-stage-txt">{esc(stage)}</div>'
    if steps:
        rows = "".join(
            f'<div class="vbx-boot-step {esc(st_)}"><span class="vbx-boot-dot"></span><span>{esc(txt)}</span></div>'
            for st_, txt in steps
        )
        extra += f'<div class="vbx-boot-steps">{rows}</div>'
    if standalone:
        return f'{meter}{extra}'
    return f'<div class="vbx-boot-barwrap"><div class="vbx-boot-stage">{meter}{extra}</div></div>'


def loading_screen(frac: float, stage: str = "", steps: Sequence[tuple] = (),
                   title: str = "", subtitle: str = "", prev_frac: float = 0.0) -> str:
    """Animated, interactive WordKin logo loading screen with real percentage progress."""
    mark = logo_html(width=168, cls="vbx-boot-img", full=False)
    emblem = (
        f'<div class="vbx-boot-emblem" tabindex="0">'
        f'<span class="vbx-boot-pulse"></span><span class="vbx-boot-pulse p2"></span>'
        f'{mark}</div>'
        '<div class="vbx-boot-wordmark">Word<b>Kin</b></div>'
    )
    orbs = (
        '<div class="vbx-boot-eq">'
        '<span class="vbx-orb" tabindex="0"></span>'
        '<span class="vbx-orb ink" tabindex="0"></span>'
        '<span class="vbx-orb" tabindex="0"></span>'
        '<span class="vbx-orb ink" tabindex="0"></span>'
        '<span class="vbx-orb" tabindex="0"></span>'
        '</div>'
    )
    bar_inner = loading_stage_bar(frac, prev_frac=prev_frac, stage=stage, steps=steps,
                                  title=title, subtitle=subtitle, standalone=True)
    return (
        f'<div class="vbx-boot-card">'
        f'<div class="vbx-boot-stage">{emblem}{orbs}{bar_inner}</div></div>'
    )


def guide_strip(items: Sequence[tuple]) -> str:
    """Compact 3-step visual guide: (kicker, description)."""
    pills = "".join(f'<div class="vbx-guide-pill"><b>{esc(k)}</b><span>{esc(v)}</span></div>' for k, v in items)
    return f'<div class="vbx-guide-row">{pills}</div>'


def dataset_acks(items: Sequence[tuple]) -> str:
    """Compact sidebar acknowledgment list: (dataset_name, brief_purpose)."""
    cards = "".join(
        f'<div class="vbx-ack-item"><b>{esc(name)}</b><span>{esc(why)}</span></div>'
        for name, why in items
    )
    return f'<div class="vbx-ack">{cards}</div>'


def meaning_prediction_card(info: dict) -> str:
    """Visual card showing predicted compositional meaning (+ attested dictionary sense if real)."""
    surf = info.get("surface", "")
    pos = info.get("pos", "word")
    composed = info.get("composed", "")
    attested = info.get("attested")
    attested_src = info.get("attested_source") or "Dictionary"
    ing_html = "".join(
        f'<div class="vbx-ack-item"><b>{esc(it["part"])} ({esc(it["role"])})</b>'
        f'<span>{esc(it["gloss"])}'
        f'{(" — " + esc(it["source"])) if it.get("source") else ""}</span></div>'
        for it in (info.get("ingredients") or [])
    )
    att_block = (
        f'<div class="vbx-note ok"><b>Attested in {esc(attested_src)} ({esc(pos)})</b>'
        f'<span>{esc(attested)}</span></div>'
        if attested else
        '<div class="vbx-note"><b>Unlisted / newly combined form</b>'
        '<span>Not found as a single dictionary headword — meaning below is composed from its combining parts.</span></div>'
    )
    return (
        f'<div class="vbx-verdict" style="margin-top:0.65rem">'
        f'<div class="big">Possible Meaning of &ldquo;{esc(surf)}&rdquo;</div>'
        f'<div class="vbx-sub" style="margin-top:0.25rem;font-size:0.96rem">{esc(composed)}</div>'
        f'</div>'
        f'{att_block}'
        f'<div class="vbx-ack" style="margin-top:0.35rem">{ing_html}</div>'
    )


def pronunciation_card_html(guide, uid: str = "wkpg", tts_bundle: Optional[dict] = None) -> str:
    """Interactive Sounds-like pronunciation card with Slow toggle, speech playback, and audio-synced 60fps visemes."""
    syls = list(guide.syllables or [guide.word])
    stress = list(guide.stress or [1] * len(syls))
    shapes = list(guide.mouth_shapes or ["mid"] * len(syls))
    visemes = list(getattr(guide, "visemes", None) or [[s] for s in shapes])
    word_bounds = [list(wb) for wb in (getattr(guide, "word_boundaries", None) or [])]
    spans = []
    for i, (s, st_val) in enumerate(zip(syls, stress)):
        if i:
            spans.append('<span class="wk-dot">&middot;</span>')
        cls = "wk-syl wk-pri" if st_val == 1 else ("wk-syl wk-sec" if st_val == 2 else "wk-syl")
        spans.append(f'<span class="{cls}" data-idx="{i}">{esc(s)}</span>')
    syl_html = "".join(spans)
    payload_js = json.dumps({
        "word": guide.word,
        "bcp47": guide.bcp47,
        "syllables": syls,
        "stress": stress,
        "shapes": shapes,
        "visemes": visemes,
        "wordBounds": word_bounds,
        "tts": tts_bundle,
    }).replace("<", "\\u003c")
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", uid) or "wkpg"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;background:transparent;color:var(--fg,#1E2430)}}
.wk-pcard{{
  border-radius:16px;padding:16px 20px;border:1px solid var(--bd,rgba(128,136,156,0.24));
  background:var(--card,rgba(128,136,156,0.06));display:flex;flex-direction:column;gap:12px;
}}
.wk-phead{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;
  padding-bottom:10px;border-bottom:1px solid var(--bd,rgba(128,136,156,0.18));}}
.wk-pword{{font-size:1.05rem;font-weight:700;text-transform:capitalize;}}
.wk-pacc{{font-size:0.84rem;color:var(--mut,rgba(128,136,156,0.9));font-weight:600;}}
.wk-pbody{{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap;}}
.wk-pleft{{flex:1 1 240px;display:flex;flex-direction:column;gap:10px;min-width:0;}}
.wk-plbl{{font-size:0.82rem;color:var(--mut,rgba(128,136,156,0.92));}}
.wk-psounds{{display:flex;align-items:center;gap:12px;flex-wrap:wrap;}}
.wk-respell{{font-size:clamp(1.6rem,4vw,2.2rem);line-height:1.15;letter-spacing:-0.01em;cursor:pointer;user-select:none;}}
.wk-dot{{opacity:0.55;margin:0 2px;}}
.wk-syl{{transition:color 0.14s ease,transform 0.14s ease;display:inline-block;opacity:0.78;font-weight:400;border-radius:6px;padding:0 2px;}}
.wk-syl.wk-pri{{text-transform:uppercase;font-weight:800;opacity:1;}}
.wk-syl.wk-sec{{font-weight:600;opacity:0.92;}}
.wk-syl:hover{{opacity:1;text-decoration:underline dotted rgba(216,22,16,0.5);}}
.wk-syl.active{{color:#D81610;transform:translateY(-2px) scale(1.05);opacity:1;}}
.wk-spk-wrap{{position:relative;display:inline-flex;align-items:center;justify-content:center;}}
.wk-spk-ring{{position:absolute;inset:-4px;border-radius:999px;border:2px solid #D81610;opacity:0;pointer-events:none;}}
.wk-spk.playing + .wk-spk-ring{{animation:wkSpkRing 0.95s ease-out infinite;}}
@keyframes wkSpkRing{{0%{{transform:scale(0.92);opacity:0.65}}100%{{transform:scale(1.42);opacity:0}}}}
.wk-spk{{
  width:38px;height:38px;border-radius:999px;border:1px solid var(--bd,rgba(128,136,156,0.3));
  background:var(--btn,rgba(128,136,156,0.12));color:inherit;cursor:pointer;position:relative;z-index:1;
  display:inline-flex;align-items:center;justify-content:center;transition:transform 0.14s,background 0.15s,border-color 0.15s;
}}
.wk-spk:hover,.wk-spk.playing{{background:rgba(216,22,16,0.14);border-color:#D81610;color:#D81610;transform:scale(1.06);}}
.wk-pctrl button[id$="_compareVoice"]{{background:transparent;color:inherit;border:1px solid #81999b;border-radius:6px;padding:5px 8px;cursor:pointer;}}
.wk-pctrl{{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-top:2px;}}
.wk-slow-btn{{display:inline-flex;align-items:center;gap:8px;background:none;border:none;color:inherit;cursor:pointer;font-size:0.86rem;font-weight:600;padding:2px 0;}}
.wk-track{{width:36px;height:20px;border-radius:999px;background:rgba(128,136,156,0.38);position:relative;transition:background 0.2s;}}
.wk-knob{{width:16px;height:16px;border-radius:50%;background:#ffffff;position:absolute;top:2px;left:2px;transition:transform 0.2s;box-shadow:0 1px 3px rgba(0,0,0,0.3);}}
.wk-slow-btn[aria-pressed="true"] .wk-track{{background:#14A39B;}}
.wk-slow-btn[aria-pressed="true"] .wk-knob{{transform:translateX(16px);}}
.wk-src{{font-size:0.75rem;color:var(--mut,rgba(128,136,156,0.88));}}
.wk-mouth-box{{
  width:154px;height:118px;border-radius:14px;overflow:hidden;flex:0 0 auto;cursor:pointer;
  background:linear-gradient(180deg,#EDF3FF 0%,#DFECFF 100%);border:1.5px solid #B7D2FF;
  display:flex;align-items:center;justify-content:center;
  box-shadow:0 4px 12px rgba(37,99,235,0.12);transition:box-shadow 0.2s,border-color 0.2s,transform 0.16s;
}}
.wk-mouth-box:hover{{transform:translateY(-1px);border-color:#7CA8FF;box-shadow:0 6px 16px rgba(37,99,235,0.2);}}
.wk-mouth-box.speaking{{border-color:#3B82F6;box-shadow:0 0 0 3px rgba(59,130,246,0.18),0 6px 16px rgba(37,99,235,0.2);}}
@media (max-width:500px){{
  .wk-pcard{{padding:8px;gap:6px}}
  .wk-pbody{{flex-wrap:nowrap;gap:6px}}
  .wk-pleft{{gap:5px;overflow-wrap:anywhere}}
  .wk-mouth-box{{width:26vw;height:22vw}}
  .wk-respell{{font-size:1.15rem}}
  .wk-psounds{{gap:4px}}
}}
</style></head>
<body>
<div class="wk-pcard" id="{safe_id}">
  <div class="wk-phead">
    <span class="wk-pword">{esc(guide.word)}</span>
    <span class="wk-pacc">{esc(guide.accent_label)}</span>
  </div>
  <div class="wk-pbody">
    <div class="wk-pleft">
      <span class="wk-plbl">Sounds like</span>
      <div class="wk-psounds">
        <div class="wk-respell" id="{safe_id}_txt" title="Click word or any syllable to hear articulation">{syl_html}</div>
        <span class="wk-spk-wrap">
          <button type="button" class="wk-spk" id="{safe_id}_play" aria-label="Listen">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3A4.5 4.5 0 0 0 14 7.97v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/>
            </svg>
          </button>
          <span class="wk-spk-ring"></span>
        </span>
      </div>
      <div class="wk-src">/{esc(guide.ipa_word)}/ · Capitals mark main stress</div>
      <div class="wk-src" id="{safe_id}_voice">{esc((tts_bundle or {}).get("voice") or "Local browser voice if available")}</div>
      <div class="wk-pctrl">
        <button type="button" class="wk-slow-btn" id="{safe_id}_slow" aria-pressed="false">
          <span class="wk-track"><span class="wk-knob"></span></span>
          <span>Slow</span>
        </button>
        <span class="wk-src">{esc(guide.source)}</span>
        <button type="button" id="{safe_id}_compareVoice" hidden
                title="Independent browser reading of the whole word. The voice may choose another pronunciation."></button>
      </div>
    </div>
    <div class="wk-mouth-box" id="{safe_id}_mbox" title="Click to listen & animate articulation">
      <svg viewBox="0 0 160 124" width="100%" height="100%" aria-label="Articulation mouth animation">
        <defs>
          <clipPath id="{safe_id}_cavClip">
            <path id="{safe_id}_cavMask" d="M 42 56 Q 80 56 118 56 Q 80 56 42 56 Z"/>
          </clipPath>
        </defs>
        <path id="{safe_id}_facefill" d="M 10 66 Q 80 124 150 66 L 160 124 L 0 124 Z" fill="#D4E5FF" opacity="0.68"/>
        <path id="{safe_id}_jaw" d="M 8 64 Q 80 122 152 64" fill="none" stroke="#8FB7FF" stroke-width="2.1" stroke-linecap="round"/>
        <path d="M 65 13 Q 80 26 95 13" fill="none" stroke="#3B7DF0" stroke-width="2.1" stroke-linecap="round"/>
        <path d="M 76 34 Q 80 37 84 34" fill="none" stroke="#B4CEFC" stroke-width="1.6" stroke-linecap="round"/>
        <path id="{safe_id}_cav" d="M 42 56 Q 80 56 118 56 Q 80 56 42 56 Z" fill="#172D5A"/>
        <g clip-path="url(#{safe_id}_cavClip)">
          <path id="{safe_id}_tongue" d="M 48 76 Q 80 62 112 76 L 116 92 L 44 92 Z" fill="#6F9DF5"/>
          <path id="{safe_id}_teeth" d="M 48 53 Q 80 56 112 53 L 110 60 Q 80 62 50 60 Z" fill="#FFFFFF"/>
        </g>
        <path id="{safe_id}_ulip" d="M 38 56 C 53 49 69 47 80 51 C 91 47 107 49 122 56 C 107 58 93 57 80 57 C 67 57 53 58 38 56 Z"
              fill="#F3F8FF" stroke="#2563EB" stroke-width="2" stroke-linejoin="round"/>
        <path id="{safe_id}_llip" d="M 38 56 C 53 57 67 57 80 57 C 93 57 107 57 122 56 C 108 67 93 69 80 69 C 67 69 52 67 38 56 Z"
              fill="#EDF4FF" stroke="#2563EB" stroke-width="2" stroke-linejoin="round"/>
        <path id="{safe_id}_seam" d="M 40 56 Q 80 57.5 120 56" fill="none" stroke="#183263" stroke-width="2.1" stroke-linecap="round"/>
        <path id="{safe_id}_chin" d="M 67 84 Q 80 81 93 84" fill="none" stroke="#B6D1FF" stroke-width="3" stroke-linecap="round"/>
      </svg>
    </div>
  </div>
</div>
<script>
(function(){{
  const D = {payload_js};
  const playBtn = document.getElementById("{safe_id}_play");
  const slowBtn = document.getElementById("{safe_id}_slow");
  const txtEl = document.getElementById("{safe_id}_txt");
  const mbox = document.getElementById("{safe_id}_mbox");
  const ulip = document.getElementById("{safe_id}_ulip");
  const llip = document.getElementById("{safe_id}_llip");
  const cav = document.getElementById("{safe_id}_cav");
  const cavMask = document.getElementById("{safe_id}_cavMask");
  const seam = document.getElementById("{safe_id}_seam");
  const jaw = document.getElementById("{safe_id}_jaw");
  const chin = document.getElementById("{safe_id}_chin");
  const teeth = document.getElementById("{safe_id}_teeth");
  const tongue = document.getElementById("{safe_id}_tongue");
  const facefill = document.getElementById("{safe_id}_facefill");

  try {{
    const pBody = window.parent.document.body;
    const cs = window.parent.getComputedStyle(pBody);
    const fg = cs.color, bg = cs.backgroundColor;
    const m = bg.match(/\\d+/g);
    const dark = m && ((+m[0]*0.299 + +m[1]*0.587 + +m[2]*0.114) < 128);
    if (dark) {{
      document.body.style.setProperty("--fg", "#F4F6FA");
      document.body.style.setProperty("--card", "rgba(255,255,255,0.045)");
      document.body.style.setProperty("--bd", "rgba(255,255,255,0.14)");
      document.body.style.setProperty("--mut", "rgba(226,232,240,0.72)");
      document.body.style.setProperty("--btn", "rgba(255,255,255,0.08)");
    }} else if (fg) {{
      document.body.style.setProperty("--fg", fg);
      document.body.style.setProperty("--card", "rgba(15,23,42,0.03)");
      document.body.style.setProperty("--bd", "rgba(15,23,42,0.14)");
      document.body.style.setProperty("--mut", "rgba(30,41,59,0.7)");
      document.body.style.setProperty("--btn", "rgba(15,23,42,0.06)");
    }}
  }} catch(e) {{}}

  const VPOSE = {{
    rest:     {{w: 42, topO:  0.0, botO:  0.0, jaw:  0.0, tY:  6.0, tuck: 0.0}},
    bilabial: {{w: 39, topO: -1.4, botO: -1.0, jaw:  0.4, tY:  5.5, tuck: 0.0}},
    fv:       {{w: 39, topO:  3.4, botO:  1.4, jaw:  1.8, tY:  4.5, tuck: 4.0}},
    th:       {{w: 38, topO:  3.2, botO:  4.4, jaw:  3.2, tY: -5.2, tuck: 0.0}},
    sz:       {{w: 43, topO:  2.8, botO:  3.0, jaw:  1.6, tY: -1.8, tuck: 0.0}},
    alv:      {{w: 38, topO:  3.0, botO:  5.0, jaw:  3.6, tY: -5.6, tuck: 0.0}},
    pal:      {{w: 26, topO:  3.8, botO:  5.4, jaw:  4.0, tY: -1.2, tuck: 0.0}},
    vel:      {{w: 36, topO:  3.0, botO:  5.8, jaw:  4.4, tY:  2.5, tuck: 0.0}},
    ee:       {{w: 52, topO:  4.8, botO:  5.4, jaw:  3.0, tY: -1.8, tuck: 0.0}},
    ih:       {{w: 46, topO:  4.2, botO:  7.4, jaw:  5.2, tY:  0.6, tuck: 0.0}},
    eh:       {{w: 44, topO:  5.0, botO: 11.4, jaw:  8.4, tY:  2.8, tuck: 0.0}},
    uh:       {{w: 36, topO:  3.8, botO:  7.8, jaw:  5.6, tY:  3.0, tuck: 0.0}},
    wide:     {{w: 38, topO:  6.4, botO: 18.0, jaw: 13.8, tY:  7.8, tuck: 0.0}},
    aw:       {{w: 25, topO:  5.6, botO: 14.2, jaw: 10.4, tY:  5.2, tuck: 0.0}},
    oh:       {{w: 20, topO:  4.4, botO: 10.0, jaw:  7.0, tY:  3.6, tuck: 0.0}},
    oo:       {{w: 13.5, topO: 4.2, botO: 6.2, jaw:  4.4, tY:  3.0, tuck: 0.0}},
    mid:      {{w: 36, topO:  3.8, botO:  7.8, jaw:  5.6, tY:  3.0, tuck: 0.0}},
    round:    {{w: 18, topO:  4.2, botO:  7.6, jaw:  5.4, tY:  3.2, tuck: 0.0}},
    smile:    {{w: 48, topO:  4.4, botO:  6.0, jaw:  3.8, tY: -1.0, tuck: 0.0}},
  }};

  const IS_CONS = {{bilabial:1, fv:1, th:1, sz:1, alv:1, pal:1, vel:1}};
  const VDUR = {{
    bilabial: 52, fv: 68, th: 68, sz: 72, alv: 52, pal: 68, vel: 50,
    uh: 95, ih: 100, eh: 115, ee: 128, wide: 138, aw: 132, oh: 108, oo: 112,
    mid: 100, round: 140, smile: 125,
  }};

  let slow = false;
  let rafId = null;
  let cachedVoices = [];
  const compareVoice = document.getElementById("{safe_id}_compareVoice");
  compareVoice.addEventListener("click", () => speakWebSpeech(null));

  function loadVoices() {{
    if (!("speechSynthesis" in window)) return [];
    cachedVoices = window.speechSynthesis.getVoices() || [];
    const exactBrowserVoice = cachedVoices.find(v => v.localService &&
      (v.lang || "").toLowerCase().replace("_","-") === D.bcp47.toLowerCase());
    compareVoice.hidden = !(exactBrowserVoice && D.tts && D.tts.exact_accent === false);
    compareVoice.textContent = "Compare " + D.bcp47 + " browser voice";
    return cachedVoices;
  }}
  if ("speechSynthesis" in window) {{
    loadVoices();
    try {{ window.speechSynthesis.addEventListener("voiceschanged", loadVoices); }} catch(e) {{}}
  }}

  function getCalStore() {{
    try {{
      const root = window.top || window;
      if (!root._wkVoiceCal) root._wkVoiceCal = {{}};
      return root._wkVoiceCal;
    }} catch(e) {{
      return (window._wkVoiceCal = window._wkVoiceCal || {{}});
    }}
  }}

  function drawPose(p) {{
    const w = p.w, tO = p.topO, bO = p.botO, j = p.jaw, tY = p.tY, tuck = p.tuck;
    const lx = 80 - w, rx = 80 + w;
    const baseY = 56;
    const press = Math.max(0, -Math.min(tO, bO));
    const uInnerY = baseY - Math.max(0, tO) + press * 0.35;
    const lInnerY = baseY + Math.max(0, bO) - tuck * 0.62 - press * 0.35;
    const openGap = Math.max(0, lInnerY - uInnerY);

    const uBow = uInnerY - 6.8 + press * 0.55;
    const uDip = uInnerY - 4.4 + press * 0.45;
    ulip.setAttribute("d",
      `M ${{lx.toFixed(1)}} ${{baseY}} ` +
      `C ${{(80 - w*0.58).toFixed(1)}} ${{(uBow - 1).toFixed(1)}} ${{(80 - w*0.24).toFixed(1)}} ${{uBow.toFixed(1)}} 80 ${{uDip.toFixed(1)}} ` +
      `C ${{(80 + w*0.24).toFixed(1)}} ${{uBow.toFixed(1)}} ${{(80 + w*0.58).toFixed(1)}} ${{(uBow - 1).toFixed(1)}} ${{rx.toFixed(1)}} ${{baseY}} ` +
      `Q 80 ${{(2 * uInnerY - baseY).toFixed(1)}} ${{lx.toFixed(1)}} ${{baseY}} Z`
    );

    const lBot = lInnerY + 9.2 - tuck * 0.45 - press * 0.35;
    llip.setAttribute("d",
      `M ${{lx.toFixed(1)}} ${{baseY}} ` +
      `Q 80 ${{(2 * lInnerY - baseY).toFixed(1)}} ${{rx.toFixed(1)}} ${{baseY}} ` +
      `C ${{(80 + w*0.62).toFixed(1)}} ${{(lBot + 1).toFixed(1)}} ${{(80 + w*0.28).toFixed(1)}} ${{lBot.toFixed(1)}} 80 ${{lBot.toFixed(1)}} ` +
      `C ${{(80 - w*0.28).toFixed(1)}} ${{lBot.toFixed(1)}} ${{(80 - w*0.62).toFixed(1)}} ${{(lBot + 1).toFixed(1)}} ${{lx.toFixed(1)}} ${{baseY}} Z`
    );

    const cavD = `M ${{(lx + 1.5).toFixed(1)}} ${{baseY}} Q 80 ${{(2 * uInnerY - baseY).toFixed(1)}} ${{(rx - 1.5).toFixed(1)}} ${{baseY}} ` +
                 `Q 80 ${{(2 * lInnerY - baseY).toFixed(1)}} ${{(lx + 1.5).toFixed(1)}} ${{baseY}} Z`;
    cav.setAttribute("d", cavD);
    cavMask.setAttribute("d", cavD);

    if (openGap > 0.8) {{
      const cavOp = Math.min(1, (openGap - 0.8) / 1.4);
      cav.setAttribute("opacity", cavOp.toFixed(2));
      seam.setAttribute("opacity", Math.max(0, 1 - cavOp).toFixed(2));
      const rawTeeth = Math.min(0.95, Math.max(tuck > 1.0 ? 0.92 : 0, (openGap - 0.9) / 2.2));
      const roundMute = Math.min(1, Math.max(0.18, (w - 17) / 14));
      teeth.setAttribute("opacity", (rawTeeth * roundMute).toFixed(2));
      const teethY = uInnerY + 4.4;
      const tSpan = Math.max(4, w - 7);
      teeth.setAttribute("d",
        `M ${{(80 - tSpan).toFixed(1)}} ${{(uInnerY - 1).toFixed(1)}} Q 80 ${{(uInnerY + 0.5).toFixed(1)}} ${{(80 + tSpan).toFixed(1)}} ${{(uInnerY - 1).toFixed(1)}} ` +
        `L ${{(80 + tSpan - 2).toFixed(1)}} ${{teethY.toFixed(1)}} Q 80 ${{(teethY + 1.2).toFixed(1)}} ${{(80 - tSpan + 2).toFixed(1)}} ${{teethY.toFixed(1)}} Z`
      );
      const tTop = lInnerY - 4.5 + tY;
      const tgSpan = Math.max(5, w - 6);
      tongue.setAttribute("d",
        `M ${{(80 - tgSpan).toFixed(1)}} ${{(lInnerY + 4).toFixed(1)}} Q 80 ${{tTop.toFixed(1)}} ${{(80 + tgSpan).toFixed(1)}} ${{(lInnerY + 4).toFixed(1)}} ` +
        `L ${{(80 + tgSpan - 2).toFixed(1)}} ${{(lInnerY + 18).toFixed(1)}} L ${{(80 - tgSpan + 2).toFixed(1)}} ${{(lInnerY + 18).toFixed(1)}} Z`
      );
    }} else {{
      cav.setAttribute("opacity", "0");
      teeth.setAttribute("opacity", "0");
      seam.setAttribute("opacity", "1");
      seam.setAttribute("stroke-width", (2.1 + press * 0.45).toFixed(2));
      seam.setAttribute("d", `M ${{(lx + 1).toFixed(1)}} ${{baseY}} Q 80 ${{(baseY + 1.4 - tO * 0.5).toFixed(1)}} ${{(rx - 1).toFixed(1)}} ${{baseY}}`);
    }}

    jaw.setAttribute("d", `M 8 64 Q 80 ${{(121 + j).toFixed(1)}} 152 64`);
    facefill.setAttribute("d", `M 10 66 Q 80 ${{(123 + j).toFixed(1)}} 150 66 L 160 124 L 0 124 Z`);
    chin.setAttribute("d", `M 67 ${{(84 + j * 0.78).toFixed(1)}} Q 80 ${{(81 + j * 0.78).toFixed(1)}} 93 ${{(84 + j * 0.78).toFixed(1)}}`);
  }}

  function buildTimeline(singleIdx, calFactor) {{
    const baseRate = slow ? 0.62 : 0.96;
    const rateFactor = (calFactor || 1.0) / baseRate;
    const keys = [{{t: 0, pose: VPOSE.rest, syl: -1}}];
    const sylRanges = [];
    let curT = 16;
    const idxs = singleIdx !== null ? [singleIdx] : D.syllables.map((_, i) => i);
    const lastPos = idxs.length - 1;

    idxs.forEach((sIdx, pos) => {{
      const seq = (D.visemes && D.visemes[sIdx] && D.visemes[sIdx].length)
        ? D.visemes[sIdx] : [D.shapes[sIdx] || "uh"];
      const st = D.stress[sIdx] || 0;
      let vScale = st === 1 ? 1.38 : (st === 2 ? 1.15 : 0.86);
      if (pos === lastPos) vScale *= 1.12;
      const sylStart = curT;

      seq.forEach((vName) => {{
        const pose = VPOSE[vName] || VPOSE.uh;
        const isCons = !!IS_CONS[vName];
        const baseDur = VDUR[vName] || 100;
        const dur = baseDur * (isCons ? 1.0 : vScale) * rateFactor;
        const peakT = curT + dur * (isCons ? 0.45 : 0.28);
        keys.push({{t: peakT, pose: pose, syl: sIdx}});
        if (!isCons) {{
          keys.push({{t: curT + dur * 0.72, pose: pose, syl: sIdx}});
        }}
        curT += dur;
      }});
      sylRanges.push({{syl: sIdx, start: sylStart, end: curT}});
    }});

    const speechEnd = curT;
    curT += 85;
    keys.push({{t: curT, pose: VPOSE.rest, syl: -1}});
    return {{keys, sylRanges, speechEnd, total: curT}};
  }}

  let activeAudio = null;
  let cancelAudio = null;

  let generation = 0;
  let speaking = false;
  function stopAnim() {{
    generation++;
    if (rafId) {{ cancelAnimationFrame(rafId); rafId = null; }}
    if (cancelAudio) {{
      try {{ cancelAudio(); }} catch(e) {{}}
      cancelAudio = null;
    }}
    if (activeAudio) {{
      try {{ activeAudio.pause(); }} catch(e) {{}}
      activeAudio = null;
    }}
    if ("speechSynthesis" in window) {{
      if (speaking) try {{ window.speechSynthesis.cancel(); }} catch(e) {{}}
    }}
    speaking = false;
    txtEl.querySelectorAll(".wk-syl").forEach(el => el.classList.remove("active"));
    playBtn.classList.remove("playing");
    mbox.classList.remove("speaking");
    drawPose(VPOSE.rest);
  }}

  function renderAtTime(keys, sylRanges, animT) {{
    let i = 0;
    while (i + 1 < keys.length && keys[i + 1].t < animT) i++;
    const k0 = keys[i], k1 = keys[Math.min(i + 1, keys.length - 1)];
    const p0 = k0.pose || VPOSE[k0.vis] || VPOSE.rest;
    const p1 = k1.pose || VPOSE[k1.vis] || VPOSE.rest;
    const span = Math.max(1, k1.t - k0.t);
    const u = Math.min(1, Math.max(0, (animT - k0.t) / span));
    const e = 0.5 - 0.5 * Math.cos(Math.PI * u);
    const pose = {{}};
    ["w", "topO", "botO", "jaw", "tY", "tuck"].forEach(k => {{
      pose[k] = p0[k] + (p1[k] - p0[k]) * e;
    }});
    drawPose(pose);

    let activeSyl = -1;
    for (let r = 0; r < sylRanges.length; r++) {{
      const sr = sylRanges[r];
      if (animT >= sr.start && animT <= sr.end) {{
        activeSyl = sr.syl;
        break;
      }}
    }}
    txtEl.querySelectorAll(".wk-syl").forEach(el => {{
      el.classList.toggle("active", +el.getAttribute("data-idx") === activeSyl);
    }});
  }}

  function playSyncedAudio(clip, singleIdx) {{
    stopAnim();
    document.getElementById("{safe_id}_voice").textContent = D.tts.voice || "Local audio";
    const audio = new Audio("data:audio/wav;base64," + clip.wav_b64);
    audio.playbackRate = slow ? 0.58 : 1.0;
    try {{
      audio.preservesPitch = true;
      audio.mozPreservesPitch = true;
      audio.webkitPreservesPitch = true;
    }} catch(e) {{}}
    activeAudio = audio;
    const keys = clip.keys || [{{t: 0, vis: "rest", syl: -1}}];
    const ranges = clip.syl_ranges || [];
    const clipSylRanges = singleIdx !== null
      ? [{{syl: singleIdx, start: 0, end: clip.dur_ms || 500}}]
      : ranges;

    playBtn.classList.add("playing");
    mbox.classList.add("speaking");

    let ended = false;
    let cancelled = false;
    cancelAudio = () => {{
      cancelled = true;
      try {{ audio.pause(); }} catch(e) {{}}
    }};
    audio.addEventListener("ended", () => {{
      if (cancelled || activeAudio !== audio) return;
      ended = true;
      stopAnim();
    }});
    audio.addEventListener("error", () => {{
      if (ended || cancelled || activeAudio !== audio) return;
      stopAnim();
      speakWebSpeech(singleIdx);
    }});

    function tick() {{
      if (ended || cancelled || activeAudio !== audio) return;
      const nowMs = (audio.currentTime || 0) * 1000.0;
      renderAtTime(keys, clipSylRanges, nowMs);
      rafId = requestAnimationFrame(tick);
    }}

    const p = audio.play();
    if (p && typeof p.then === "function") {{
      p.then(() => {{
        if (!cancelled && activeAudio === audio) rafId = requestAnimationFrame(tick);
      }}).catch(() => {{
        if (cancelled || activeAudio !== audio) return;
        stopAnim();
        speakWebSpeech(singleIdx);
      }});
    }} else {{
      rafId = requestAnimationFrame(tick);
    }}
  }}

  function playTimeline(singleIdx, calFactor, syncState) {{
    const tl = buildTimeline(singleIdx, calFactor);
    syncState.tl = tl;
    let prevNow = performance.now();
    let animT = 0;
    playBtn.classList.add("playing");
    mbox.classList.add("speaking");

    function frame(now) {{
      const dt = Math.min(48, Math.max(0, now - prevNow));
      prevNow = now;

      let speed = 1.0;
      if (syncState.ended) {{
        speed = animT < tl.speechEnd ? 2.5 : 1.0;
      }} else if (syncState.hasAudio && animT >= tl.speechEnd - 18) {{
        speed = 0.12;
      }}
      animT += dt * speed;

      if (syncState.seekTo !== null) {{
        animT = animT + (syncState.seekTo - animT) * 0.45;
        if (Math.abs(syncState.seekTo - animT) < 6) syncState.seekTo = null;
      }}

      if (animT >= tl.total) {{
        stopAnim();
        return;
      }}
      renderAtTime(tl.keys, tl.sylRanges, animT);
      rafId = requestAnimationFrame(frame);
    }}
    rafId = requestAnimationFrame(frame);
  }}

  function speakWebSpeech(singleIdx = null) {{
    stopAnim();
    const run = generation;
    const spokenText = singleIdx !== null ? (D.syllables[singleIdx] || D.word) : D.word;
    const calStore = getCalStore();
    let voiceKey = D.bcp47 + (slow ? "_slow" : "_norm");
    let chosenVoice = null;
    if ("speechSynthesis" in window) {{
      const voices = cachedVoices.length ? cachedVoices : loadVoices();
      const prefix = D.bcp47.toLowerCase();
      chosenVoice = voices.find(v => v.localService && (v.lang || "").toLowerCase().replace("_","-") === prefix)
        || voices.find(v => v.localService && (v.lang || "").toLowerCase().startsWith(prefix.split("-")[0]))
        || null;
      if (chosenVoice) voiceKey = (chosenVoice.voiceURI || chosenVoice.name) + (slow ? "_slow" : "_norm");
    }}
    const calFactor = calStore[voiceKey] || 1.0;
    const syncState = {{ended: false, hasAudio: false, seekTo: null, tl: null}};
    let started = false;
    let startedAt = 0;

    function kick(hasAudio) {{
      if (run !== generation || started) return;
      started = true;
      startedAt = performance.now();
      syncState.hasAudio = !!hasAudio;
      playTimeline(singleIdx, calFactor, syncState);
    }}

    if (chosenVoice) {{
      try {{
        const u = new SpeechSynthesisUtterance(spokenText);
        u.lang = D.bcp47;
        u.rate = slow ? 0.56 : 0.94;
        u.voice = chosenVoice;
        document.getElementById("{safe_id}_voice").textContent = chosenVoice.name || chosenVoice.lang;
        u.onstart = () => kick(true);
        u.onerror = () => {{
          if (run !== generation) return;
          speaking = false;
          syncState.ended = true;
          document.getElementById("{safe_id}_voice").textContent = "Voice unavailable · animation only";
          kick(false);
        }};
        u.onboundary = (ev) => {{
          if (!syncState.tl || singleIdx !== null || ev.name !== "word") return;
          const ci = ev.charIndex || 0;
          if (ci <= 0 || !D.wordBounds || !D.wordBounds.length) return;
          let targetSyl = -1;
          for (let b = 0; b < D.wordBounds.length; b++) {{
            if (ci >= D.wordBounds[b][0]) targetSyl = D.wordBounds[b][1];
          }}
          if (targetSyl >= 0) {{
            const sr = syncState.tl.sylRanges.find(x => x.syl === targetSyl);
            if (sr) syncState.seekTo = sr.start;
          }}
        }};
        u.onend = () => {{
          if (run !== generation) return;
          speaking = false;
          syncState.ended = true;
          if (started && startedAt && syncState.tl && singleIdx === null) {{
            const actualMs = performance.now() - startedAt;
            const predMs = Math.max(80, syncState.tl.speechEnd / calFactor);
            const rawRatio = actualMs / predMs;
            if (rawRatio > 0.45 && rawRatio < 2.2) {{
              const clamped = Math.min(1.65, Math.max(0.60, rawRatio));
              calStore[voiceKey] = calFactor * 0.55 + clamped * 0.45;
            }}
          }}
        }};
        speaking = true;
        window.speechSynthesis.speak(u);
        return;
      }} catch(e) {{}}
    }}
    document.getElementById("{safe_id}_voice").textContent = "No local audio available · animation only";
    kick(false);
  }}

  function speak(singleIdx = null) {{
    if (D.tts) {{
      const clip = singleIdx !== null
        ? (D.tts.syllables && D.tts.syllables[singleIdx])
        : D.tts.word;
      if (clip && clip.wav_b64) {{
        playSyncedAudio(clip, singleIdx);
        return;
      }}
    }}
    speakWebSpeech(singleIdx);
  }}

  slowBtn.addEventListener("click", () => {{
    slow = !slow;
    slowBtn.setAttribute("aria-pressed", slow ? "true" : "false");
    if (activeAudio) {{
      activeAudio.playbackRate = slow ? 0.58 : 1.0;
    }}
  }});
  playBtn.addEventListener("click", () => speak(null));
  mbox.addEventListener("click", () => speak(null));
  txtEl.addEventListener("click", (ev) => {{
    const sp = ev.target && ev.target.closest ? ev.target.closest(".wk-syl") : null;
    if (sp && sp.hasAttribute("data-idx")) {{
      speak(+sp.getAttribute("data-idx"));
    }} else {{
      speak(null);
    }}
  }});
  drawPose(VPOSE.rest);
}})();
</script>
</body></html>"""
