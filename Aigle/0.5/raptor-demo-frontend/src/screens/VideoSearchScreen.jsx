import React, { useState, useRef, useEffect } from 'react'
import { createPortal } from 'react-dom'
import VideoPlayer from '../components/VideoPlayer.jsx'
import { parseSegText, SEG_LABEL_CLASS } from '../components/SegmentedText.jsx'
import { useAuth } from '../contexts/AuthContext.jsx'
import { apiVideoSearch, apiGetVideoUrl, apiGetThumbnailUrl } from '../api/client.js'
import { FaceThumb } from '../components/VideoIdentityDetail.jsx'
import Popover from '../components/Popover.jsx'

const DEFAULT_TOP_K = 10, DEFAULT_SCORE = 0.52, DEFAULT_MULT = 5

export default function VideoSearchPanel() {
  const { token } = useAuth()
  const [query, setQuery] = useState('')
  const [topK, setTopK] = useState(DEFAULT_TOP_K)
  const [scoreThreshold, setScoreThreshold] = useState(DEFAULT_SCORE)
  const [candidateMultiplier, setCandidateMultiplier] = useState(DEFAULT_MULT)
  const [tuningOpen, setTuningOpen] = useState(false)
  const tuningBtnRef = useRef(null)
  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState(null)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState(null) // a result video, or null = grid view
  const tuned = topK !== DEFAULT_TOP_K || scoreThreshold !== DEFAULT_SCORE || candidateMultiplier !== DEFAULT_MULT

  const handleSearch = async () => {
    if (!query.trim()) return
    setLoading(true); setResults(null); setError(''); setSelected(null)
    try {
      const data = await apiVideoSearch(token, { query, top_k:topK, score_threshold:scoreThreshold, candidate_multiplier:candidateMultiplier })
      setResults(data)
    } catch (err) { setError(err.message) }
    finally { setLoading(false) }
  }

  return (
    <div className="flex-1 flex flex-col min-h-0">
      <div className="page-header">
        <h1 className="page-title">Video Search</h1>
        <p className="page-desc flex items-center gap-1.5">
          Describe what you're looking for, and search finds matching moments across every uploaded video.
          <span className="text-xs cursor-help" style={{ color: 'var(--text-muted)' }}
            title="4-way RRF (BM25 + Vector + GraphRAG + TKG) with cross-encoder reranking, plus People name/alias matches shown per video.">ⓘ</span>
        </p>
      </div>

      <div className="flex-1 overflow-y-auto px-6 py-6">
        {/* Calm default: the search field is the one thing on screen. Tuning
            params are progressive disclosure behind a button, not a
            permanently visible row -- most searches never touch them. */}
        <div className="flex gap-2">
          <input className="input-field flex-1 !py-3 !text-base"
            placeholder="Describe what you're looking for in the videos…"
            value={query} onChange={e=>setQuery(e.target.value)}
            onKeyDown={e=>e.key==='Enter'&&handleSearch()}/>
          <div className="relative">
            <button ref={tuningBtnRef} onClick={() => setTuningOpen(v => !v)}
              className="btn-secondary h-full px-3" title="Search tuning" aria-label="Search tuning">
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" className="w-4 h-4">
                <circle cx="8" cy="8" r="2.2"/>
                <path strokeLinecap="round" d="M8 2v1.3M8 12.7V14M14 8h-1.3M3.3 8H2M12.1 3.9l-.9.9M4.8 11.2l-.9.9M12.1 12.1l-.9-.9M4.8 4.8l-.9-.9"/>
              </svg>
              {tuned && <span className="w-1.5 h-1.5 rounded-full flex-shrink-0 ml-1" style={{ background: 'var(--accent)' }} />}
            </button>
            <Popover open={tuningOpen} onClose={() => setTuningOpen(false)} anchorRef={tuningBtnRef} align="right" width={260}>
              <div className="space-y-3">
                <label className="block">
                  <span className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Top K videos</span>
                  <input className="input-field" type="number" min={1} max={50} value={topK} onChange={e=>setTopK(Number(e.target.value))}/>
                </label>
                <label className="block">
                  <span className="flex items-center justify-between mb-1.5">
                    <span className="text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>Score threshold</span>
                    <span className="text-xs font-mono font-semibold" style={{ color: 'var(--accent-text)' }}>{scoreThreshold.toFixed(2)}</span>
                  </span>
                  <input type="range" min={0} max={1} step={0.01} value={scoreThreshold}
                    onChange={e=>setScoreThreshold(Number(e.target.value))}
                    className="w-full h-1.5 rounded-full appearance-none cursor-pointer" style={{ accentColor: 'var(--accent)' }}/>
                </label>
                <label className="block">
                  <span className="block text-xs font-medium mb-1.5" style={{ color: 'var(--text-secondary)' }}>Candidate multiplier</span>
                  <input className="input-field" type="number" min={1} max={20} value={candidateMultiplier} onChange={e=>setCandidateMultiplier(Number(e.target.value))}/>
                </label>
              </div>
            </Popover>
          </div>
          <button onClick={handleSearch} disabled={loading||!query.trim()} className="btn-primary px-6">
            {loading ? <Spinner/> : (
              <span className="flex items-center gap-1.5">
                <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" className="w-3.5 h-3.5">
                  <circle cx="7" cy="7" r="4.5"/><path strokeLinecap="round" d="M10.5 10.5L14 14"/>
                </svg>
                Search
              </span>
            )}
          </button>
        </div>

        {error && <div className="error-box mt-5">{error}</div>}

        {results && selected && (
          <div className="mt-5">
            <VideoResultDetail video={selected} rank={results.results.indexOf(selected)+1} token={token}
              onBack={() => setSelected(null)}/>
          </div>
        )}

        {results && !selected && (
          <div className="mt-5">
            <div className="flex items-center gap-3 mb-5">
              <span className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                {results.total} video{results.total!==1?'s':''} found
              </span>
              <span className="text-xs" style={{ color: 'var(--text-muted)' }}>for "{results.query}"</span>
              <div className="flex-1 divider"/>
            </div>

            {results.results?.length===0 ? (
              <div className="text-center py-16">
                <div className="w-16 h-16 rounded-2xl flex items-center justify-center mx-auto mb-4"
                  style={{ background: 'var(--bg-raised)', border: '1px solid var(--border)' }}>
                  <svg viewBox="0 0 24 24" fill="none" stroke="var(--text-muted)" strokeWidth="1.5" className="w-8 h-8">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 10.5l4.72-4.72a.75.75 0 011.28.53v11.38a.75.75 0 01-1.28.53l-4.72-4.72M4.5 18.75h9a2.25 2.25 0 002.25-2.25v-9a2.25 2.25 0 00-2.25-2.25h-9A2.25 2.25 0 002.25 7.5v9a2.25 2.25 0 002.25 2.25z"/>
                  </svg>
                </div>
                <p className="text-sm" style={{ color: 'var(--text-muted)' }}>No videos matched the search criteria.</p>
              </div>
            ) : (
              <div className="grid gap-4" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 260px))' }}>
                {results.results?.map((video,i)=>
                  <VideoGridCard key={video.video_id} video={video} rank={i+1} token={token} onClick={() => setSelected(video)}/>)}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

// A video with zero content-retriever hits only got into the results list
// via a name/alias match (see video_search's own docstring) -- its `score`
// is face-detection confidence, not a content-relevance score, and isn't
// comparable to the other cards' scores even though it shares the field.
const isPeopleOnlyMatch = video => !video.segments?.length && video.people?.length > 0

// Grid view: thumbnail-led, same pattern as the Identity page's video
// library (VideoThumbCard) -- one consistent "this is how Raptor shows a
// list of videos" language app-wide. Click opens the detail view below.
function VideoGridCard({ video, rank, token, onClick }) {
  const [thumbUrl, setThumbUrl] = useState(null)
  const [failed, setFailed] = useState(false)
  const objectUrlRef = useRef(null)
  const score = Number(video.score)
  const peopleOnly = isPeopleOnlyMatch(video)
  const scoreColor = peopleOnly ? '#d8b4fe' : score>0.7 ? '#34d399' : score>0.5 ? '#fbbf24' : '#94a3b8'

  useEffect(() => {
    if (!video.asset_path) { setFailed(true); return }
    let cancelled = false
    apiGetThumbnailUrl(token, video.asset_path, video.video_id, 1)
      .then(url => {
        if (cancelled) { URL.revokeObjectURL(url); return }
        objectUrlRef.current = url
        setThumbUrl(url)
      })
      .catch(() => { if (!cancelled) setFailed(true) })
    return () => {
      cancelled = true
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current)
    }
  }, [token, video.asset_path, video.video_id])

  return (
    <button onClick={onClick}
      className="text-left group rounded-2xl overflow-hidden transition-all duration-200 hover:-translate-y-1"
      style={{ background: 'var(--glass-bg)', border: '1px solid var(--glass-border)', boxShadow: 'var(--shadow-card)' }}>
      <div className="relative overflow-hidden aspect-video flex items-center justify-center" style={{ background: 'var(--bg-raised)' }}>
        {thumbUrl ? (
          <img src={thumbUrl} alt="" className="w-full h-full object-cover transition-transform duration-300 group-hover:scale-105" />
        ) : failed ? (
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.4" className="w-8 h-8 opacity-40" style={{ color: 'var(--text-muted)' }}>
            <rect x="2" y="4.5" width="12" height="11" rx="1.5"/><path strokeLinecap="round" strokeLinejoin="round" d="M14 8l4-2.5v7L14 10.5"/>
          </svg>
        ) : (
          <Spinner/>
        )}
        <span className="absolute top-2 left-2 text-[11px] font-semibold px-1.5 py-0.5 rounded-md" style={{ background:'rgba(0,0,0,0.6)', color:'#fff' }}>#{rank}</span>
        <span className="absolute top-2 right-2 text-[12px] font-mono font-bold px-2 py-0.5 rounded-lg flex items-center gap-1"
          style={{ background:'rgba(0,0,0,0.6)', color:scoreColor }}
          title={peopleOnly ? 'Found by face match only -- not a content-relevance score' : 'Content-relevance score'}>
          {peopleOnly && (
            <svg viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3" aria-hidden="true">
              <circle cx="8" cy="5.5" r="2.5"/><path d="M3 14c0-2.8 2.2-5 5-5s5 2.2 5 5"/>
            </svg>
          )}
          {score.toFixed(2)}
        </span>
        <div className="absolute inset-0 transition-opacity duration-200 opacity-0 group-hover:opacity-100 flex items-center justify-center" style={{ background:'rgba(0,0,0,0.2)' }}>
          <div className="w-10 h-10 rounded-full flex items-center justify-center" style={{ background:'rgba(255,255,255,0.18)', backdropFilter:'blur(4px)' }}>
            <svg viewBox="0 0 16 16" fill="white" className="w-4 h-4 ml-0.5"><path d="M4 2.5l9 5.5-9 5.5z"/></svg>
          </div>
        </div>
      </div>
      <div className="px-3 py-2.5">
        <p className="text-xs font-medium truncate" style={{ color: 'var(--text-primary)' }}>{video.filename || video.asset_path?.split('/').pop() || 'Untitled Video'}</p>
        <p className="text-[11px] mt-1" style={{ color: 'var(--text-muted)' }}>
          {video.upload_time ? new Date(video.upload_time).toLocaleDateString('zh-TW') : video.video_id?.slice(0,16)+'…'}
        </p>
      </div>
    </button>
  )
}

// Detail view: back button + sticky player on the left, score/sources/
// segments/people on the right -- the same split the Identity page's own
// video detail screen uses.
function VideoResultDetail({ video, rank, token, onBack }) {
  const [playUrl, setPlayUrl] = useState(null)
  const [videoError, setVideoError] = useState(false)
  const videoRef = useRef(null)
  const score = Number(video.score)
  const peopleOnly = isPeopleOnlyMatch(video)
  const scoreColor = peopleOnly ? '#d8b4fe' : score>0.7 ? '#34d399' : score>0.5 ? '#fbbf24' : '#94a3b8'

  useEffect(() => {
    let cancelled = false
    apiGetVideoUrl(token, video.asset_path, video.video_id)
      .then(url => { if (!cancelled) setPlayUrl(url || video.asset_url) })
      .catch(() => { if (!cancelled) setPlayUrl(video.asset_url) })
    return () => { cancelled = true }
  }, [token, video.asset_path, video.video_id])

  const seekTo = startTime => {
    setVideoError(false)
    if (videoRef.current && startTime != null) { videoRef.current.currentTime = startTime; videoRef.current.play().catch(() => {}) }
  }

  return (
    <>
      <div className="flex items-center gap-3 mb-4 min-w-0">
        <button onClick={onBack} aria-label="Back to results"
          className="flex items-center gap-1.5 pl-2.5 pr-3.5 h-9 rounded-xl transition-colors flex-shrink-0 text-xs font-semibold focus-visible:outline focus-visible:outline-2"
          style={{ color: 'var(--text-primary)', background: 'var(--bg-raised)', border: '1px solid var(--border-md)', outlineColor: 'var(--accent)' }}
          onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-overlay)'}
          onMouseLeave={e => e.currentTarget.style.background = 'var(--bg-raised)'}>
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2" className="w-3.5 h-3.5 flex-shrink-0">
            <path strokeLinecap="round" strokeLinejoin="round" d="M10 3L5 8l5 5"/>
          </svg>
          Back
        </button>
        <div className="min-w-0">
          <p className="text-sm font-medium truncate" style={{ color: 'var(--text-primary)' }}>{video.filename || video.asset_path?.split('/').pop() || 'Untitled Video'}</p>
          <p className="text-[12px] font-mono" style={{ color: 'var(--text-muted)' }}>
            {video.video_id?.slice(0,16)}…{video.upload_time && ` · ${new Date(video.upload_time).toLocaleDateString('zh-TW')}`}
          </p>
        </div>
      </div>

      {/* A portrait clip stays narrow no matter how tall it's allowed to
          grow (width scales with height by its own small aspect ratio), so
          growing the video further barely closes the gap on a wide
          viewport -- centering the row instead turns one-sided dead space
          into balanced margins, which reads as an intentional layout
          rather than something missing on the right. w-fit lets the row
          shrink to its children's real combined width so mx-auto has
          something to center; a wide landscape video that already fills
          the row makes this a no-op. */}
      <div className="flex gap-6 items-start flex-wrap xl:flex-nowrap w-fit mx-auto max-w-full">
        {/* No JS-computed pixel width here -- that capped out at a fixed
            number regardless of how much room the viewport actually had, so
            a bigger window never made the video any bigger. Height-capped
            to a viewport fraction (80vh) instead, with the video's own
            w-auto/h-auto sizing to that height by its real aspect ratio --
            genuinely responsive, and still no letterboxing since the box is
            exactly the clip's own shape at that height.
            A 16:9 clip at 80vh tall can still compute out past 1300px wide
            on a big screen, which left almost nothing beside it for the
            segments column -- a landscape clip needed a width ceiling
            alongside the height one, same as portrait needed centering, so
            there are now two independent caps (max-h-[80vh], max-w-1000px)
            and the smaller one wins, whichever shape the clip is. */}
        {/* An explicit numeric maxWidth on both wrappers, not w-fit --
            fit-content measured these against the video's unconstrained
            intrinsic size rather than its own max-w cap, so the
            black letterboxing frame stayed ~1250px wide even once the
            video inside it was correctly capped at 900px, and the
            segments column still had no more room than before. A plain
            number here isn't ambiguous the same way. */}
        <div className="flex-shrink-0 self-start sticky top-0" style={{ maxWidth: 1000 }}>
          <div className="rounded-2xl overflow-hidden flex items-center justify-center" style={{ border: '1px solid var(--border)', boxShadow: 'var(--shadow-card)', background: '#000', maxHeight: '80vh', maxWidth: 1000 }}>
            {!playUrl ? (
              <div className="aspect-video flex items-center justify-center w-full" style={{ background: 'var(--bg-raised)', width: 480 }}><Spinner/></div>
            ) : !videoError ? (
              <VideoPlayer ref={videoRef} src={playUrl} assetPath={video.asset_path} className="block max-h-[80vh] max-w-[min(100%,1000px)] w-auto h-auto" onError={() => setVideoError(true)}/>
            ) : (
              <div className="p-3 rounded-xl flex items-center justify-between gap-3" style={{ background:'var(--warning-dim)', border:'1px solid var(--warning-border)' }}>
                <p className="text-[12px]" style={{ color:'var(--warning-text)' }}>This format can’t play in the browser. Download it to open in a separate player.</p>
                <a href={playUrl} target="_blank" rel="noreferrer" className="btn-secondary text-xs flex-shrink-0">↓ Download</a>
              </div>
            )}
          </div>
        </div>

        {/* A grid here (tried, reverted) read as segments laid out
            horizontally, which wasn't wanted -- this stays a single
            vertical list of cards. Capping the column's own width keeps
            individual cards from ballooning when a portrait video leaves a
            lot of room beside it; making the video itself fill far more of
            that room (above vh cap bumped 70->80) closes most of the gap.
            640 (the first cap) still dwarfed a narrow portrait clip beside
            it -- segments column outweighing the actual video it's
            describing read as its own kind of imbalance, so tightened to
            520, closer to the video's own scale for that case. */}
        <div className="flex-1 min-w-0" style={{ minWidth: 380, maxWidth: 520 }}>
          <div className="card">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2.5">
                <span className="text-xs font-semibold px-2 py-1 rounded-lg" style={{ background: 'var(--bg-raised)', border:'1px solid var(--border-md)', color: 'var(--text-secondary)' }}>#{rank}</span>
                <div className="w-16 h-2 rounded-full overflow-hidden" style={{ background: 'var(--bg-overlay)' }}>
                  <div className="h-full rounded-full" style={{ width:`${Math.min(100,score*100)}%`, background:scoreColor }}/>
                </div>
                <span className="text-sm font-mono font-bold" style={{ color:scoreColor }}>{score.toFixed(4)}</span>
                {peopleOnly && (
                  <span className="badge badge-purple text-[11px]" title="No content-retriever hit this video -- found only by matching a person's name/alias; the number above is face-match confidence, not a relevance score">
                    <svg viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3" aria-hidden="true">
                      <circle cx="8" cy="5.5" r="2.5"/><path d="M3 14c0-2.8 2.2-5 5-5s5 2.2 5 5"/>
                    </svg>
                    person match only
                  </span>
                )}
              </div>
              {playUrl && (
                <a href={playUrl} target="_blank" rel="noreferrer" title="Download"
                  className="text-xs px-2.5 py-1 rounded-lg transition-all duration-150 flex items-center gap-1"
                  style={{ background:'var(--bg-raised)', border:'1px solid var(--border-md)', color:'var(--text-secondary)' }}>
                  <svg viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.5" className="w-3 h-3">
                    <path strokeLinecap="round" d="M7 2v7m0 0l-2.5-2.5M7 9l2.5-2.5M2 11.5h10"/>
                  </svg>
                </a>
              )}
            </div>

            <div className="flex gap-1.5 flex-wrap">
              {getSourceTags(video.segments).map(src=><span key={src} className="badge text-[11px]">{src}</span>)}
            </div>

            <PeopleRow people={video.people} onPlay={playUrl ? seekTo : null}/>

            {video.segments?.length > 0 && (
              <div className="mt-3 pt-3" style={{ borderTop:'1px solid var(--border)' }}>
                <p className="text-[12px] font-semibold uppercase tracking-wide mb-1.5" style={{ color:'var(--text-muted)' }}>
                  {video.segments.length} segment{video.segments.length!==1?'s':''}
                </p>
                <div className="space-y-3">
                  {video.segments.map((seg,j)=><SegmentRow key={j} seg={seg} token={token} assetPath={video.asset_path} videoId={video.video_id} onPlay={playUrl?()=>seekTo(seg.start_time):null}/>)}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  )
}

const timeStr = t => t!=null ? `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}` : '?'

// Redesigned per real reference patterns (YouTube's own transcript search,
// Google's "key moments", and the compact-card UX guidance for video
// search results: thumbnail + short reason + time range + one action) --
// found by actually looking up how this is usually done, not guessed from
// memory. The previous version collapsed EVERYTHING (including the one
// human-readable summary) behind a chevron; this list IS the page's
// primary content, not a secondary citation drawer like Chat's sources
// modal, so the contextual summary -- the "short reason" -- now always
// shows. Only the raw ocr/asr/lvlm signals stay behind a small toggle,
// same reasoning as before: noisy machine output, not a scannable summary.
function SegmentRow({ seg, onPlay, token, assetPath, videoId }) {
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [thumbUrl, setThumbUrl] = useState(null)
  const [thumbFailed, setThumbFailed] = useState(false)
  const objectUrlRef = useRef(null)
  const parts = parseSegText(seg.text)
  const lead = parts.find(p => p.label === 'contextual')
  const rest = parts.filter(p => p !== lead)
  const segScore = Number(seg.score)
  const scoreColor = segScore>0.7?'#34d399':segScore>0.5?'#fbbf24':'#94a3b8'

  useEffect(() => {
    if (!assetPath || seg.start_time == null) { setThumbFailed(true); return }
    let cancelled = false
    apiGetThumbnailUrl(token, assetPath, videoId, Math.max(1, Math.round(seg.start_time)))
      .then(url => {
        if (cancelled) { URL.revokeObjectURL(url); return }
        objectUrlRef.current = url
        setThumbUrl(url)
      })
      .catch(() => { if (!cancelled) setThumbFailed(true) })
    return () => { cancelled = true; if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current) }
  }, [token, assetPath, videoId, seg.start_time])

  // Side-by-side (thumbnail left, text right) looked clean in isolation but
  // broke down in this column's real width: the thumbnail's own width ate
  // into the space left for time-range + score + source badges, so that
  // header line wrapped across two or three lines instead of sitting on
  // one -- cramped, not clean. Stacking the thumbnail full-width on top
  // (closer to how YouTube's own search-result cards are built) gives the
  // header line the full column width to lay out on one row, and the
  // thumbnail room to actually read as an image instead of a 45px stub.
  return (
    <div className="rounded-xl overflow-hidden" style={{ background:'var(--bg-raised)', border:'1px solid var(--border)' }}>
      <button onClick={onPlay} disabled={!onPlay} aria-label={`Play from ${timeStr(seg.start_time)}`}
        className="relative block w-full aspect-video" style={{ background: '#000', cursor: onPlay ? 'pointer' : 'default' }}>
        {thumbUrl && <img src={thumbUrl} alt="" className="w-full h-full object-cover" />}
        {!thumbUrl && !thumbFailed && <div className="absolute inset-0" style={{ background: 'var(--bg-overlay)' }} />}
        <span className="absolute left-2 bottom-2 text-[11px] font-mono font-semibold px-1.5 py-0.5 rounded"
          style={{ background: 'rgba(0,0,0,0.65)', color: 'white' }}>
          {timeStr(seg.start_time)} – {timeStr(seg.end_time)}
        </span>
        {onPlay && (
          <div className="absolute inset-0 flex items-center justify-center transition-opacity opacity-0 hover:opacity-100" style={{ background: 'rgba(0,0,0,0.35)' }}>
            <div className="w-9 h-9 rounded-full flex items-center justify-center" style={{ background: 'rgba(255,255,255,0.9)' }}>
              <svg viewBox="0 0 10 10" fill="black" className="w-3 h-3 ml-0.5"><path d="M2 1.5l6 3.5-6 3.5z"/></svg>
            </div>
          </div>
        )}
      </button>

      <div className="p-2.5">
        <div className="flex items-center justify-between gap-2 mb-1.5">
          <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
            {seg.sources?.map(s=><span key={s} className="badge text-[11px]">{s}</span>)}
          </div>
          <span className="text-xs font-mono font-bold flex-shrink-0" style={{ color: scoreColor }}>{segScore.toFixed(4)}</span>
        </div>
        {lead && <p className="text-sm leading-relaxed" style={{ color:'var(--text-primary)' }}>{lead.content}</p>}
        {rest.length > 0 && (
          <>
            <button onClick={() => setDetailsOpen(v => !v)} aria-expanded={detailsOpen}
              className="text-xs font-medium mt-2 px-2.5 py-1.5 rounded-lg flex items-center gap-1.5 transition-colors"
              style={{ color: 'var(--text-secondary)', background: 'var(--bg-overlay)', border: '1px solid var(--border-md)' }}
              onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-sidebar-hover)'}
              onMouseLeave={e => e.currentTarget.style.background = 'var(--bg-overlay)'}>
              <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" className="w-3 h-3 flex-shrink-0 transition-transform"
                style={{ transform: detailsOpen ? 'rotate(180deg)' : 'none' }}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4 6l4 4 4-4"/>
              </svg>
              {rest.length} more detail{rest.length !== 1 ? 's' : ''} ({rest.map(p => p.label).join(', ')})
            </button>
            {detailsOpen && (
              <div className="space-y-3 mt-1.5 max-h-72 overflow-y-auto rounded-lg p-2.5" style={{ background: 'var(--bg-overlay)' }}>
                {rest.map((p, i) => (
                  <div key={i}>
                    {p.label && (
                      <span className={`badge text-[11px] uppercase tracking-widest font-bold mb-1 ${SEG_LABEL_CLASS[p.label] || 'badge-accent'}`}>
                        {p.label}
                      </span>
                    )}
                    <p className="text-sm leading-relaxed" style={{ color:'var(--text-primary)' }}>{p.content}</p>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}

// Many PersonHits can share one identity_id (one chip per appearance made
// the row unreadable for anyone with several hits in one video) -- group
// into one chip per identity, showing count instead, expandable to see
// each individual appearance.
function groupPeopleByIdentity(people) {
  const map = new Map()
  for (const p of people || []) {
    if (!map.has(p.identity_id)) map.set(p.identity_id, [])
    map.get(p.identity_id).push(p)
  }
  return [...map.values()]
}

function PeopleRow({ people, onPlay }) {
  const [openGroup, setOpenGroup] = useState(null) // array of hits for one identity, or null
  const groups = groupPeopleByIdentity(people)
  if (!groups.length) return null
  return (
    <>
      <div className="flex items-center gap-2 flex-wrap mt-3 pt-3" style={{ borderTop:'1px solid var(--border)' }}>
        <span className="text-[12px] font-semibold uppercase tracking-wide" style={{ color:'var(--text-muted)' }}>People</span>
        {groups.map(hits => {
          const best = hits.reduce((a, b) => (b.confidence || 0) > (a.confidence || 0) ? b : a, hits[0])
          return (
            <button key={best.identity_id} onClick={() => onPlay && setOpenGroup(hits)} disabled={!onPlay}
              className="flex items-center gap-1.5 pl-1 pr-2.5 py-1 rounded-full transition-all duration-150 max-w-[220px] focus-visible:outline focus-visible:outline-2"
              style={{ background: 'var(--bg-raised)', border: '1px solid var(--border-md)', cursor: onPlay ? 'pointer' : 'default', outlineColor: 'var(--accent)' }}
              title={`${best.identity_name} · ${hits.length} appearance${hits.length !== 1 ? 's' : ''}`}>
              <span className="w-6 h-6 rounded-full overflow-hidden flex-shrink-0 inline-flex" style={{ background:'var(--bg-overlay)' }}>
                <FaceThumb url={best.keyframe_url} />
              </span>
              <span className="text-xs font-medium truncate min-w-0" style={{ color:'var(--text-primary)' }}>{best.identity_name}</span>
              {hits.length > 1
                ? <span className="text-[11px] font-mono flex-shrink-0 whitespace-nowrap" style={{ color:'var(--text-muted)' }}>×{hits.length}</span>
                : best.confidence != null && <span className="text-[11px] font-mono flex-shrink-0 whitespace-nowrap" style={{ color:'var(--text-muted)' }}>{Number(best.confidence).toFixed(2)}</span>}
            </button>
          )
        })}
      </div>

      {openGroup && (
        <PersonHitsModal hits={openGroup} onClose={() => setOpenGroup(null)}
          onSeek={t => { onPlay?.(t); setOpenGroup(null) }} />
      )}
    </>
  )
}

function PersonHitsModal({ hits, onClose, onSeek }) {
  // Portal to <body>: a `.card` ancestor's backdrop-filter becomes the
  // containing block for position:fixed descendants (CSS spec behavior),
  // which traps a plain fixed modal inside the card it was opened from
  // instead of the viewport -- this is what rendered the popup inline,
  // undimmed, clipped by the card below instead of centered over the page.
  return createPortal((
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4" style={{ background: 'rgba(0,0,0,0.55)' }}
      onClick={onClose}>
      <div className="card w-full max-w-2xl" style={{ background: 'var(--bg-overlay)', boxShadow: '0 0 0 1.5px rgba(255,255,255,0.3), 0 25px 70px -10px rgba(0,0,0,0.8)' }} onClick={e => e.stopPropagation()}>
        <div className="flex items-center justify-between mb-4">
          <p className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
            {hits[0].identity_name} · {hits.length} appearance{hits.length !== 1 ? 's' : ''}
          </p>
          <button onClick={onClose} aria-label="Close" className="text-sm w-7 h-7 flex items-center justify-center rounded-lg transition-colors focus-visible:outline focus-visible:outline-2"
            style={{ color: 'var(--text-muted)', outlineColor: 'var(--accent)' }}><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" className="w-4 h-4"><path strokeLinecap="round" d="M4 4l8 8M12 4l-8 8"/></svg></button>
        </div>

        {/* Horizontal, wrapping grid -- same pattern as the Identity page's trace popup */}
        <div className="flex flex-wrap gap-3 max-h-[60vh] overflow-y-auto pr-1">
          {hits.map((p, i) => (
            <button key={p.trace_id || i} onClick={() => onSeek(p.start_time)}
              aria-label={`Jump to ${timeStr(p.start_time)}`}
              // origin-bottom: a bottom-row tile's hover:scale grows upward
              // instead of downward, so it never pokes past this list's own
              // bottom edge. Growing centered (the default) pushed the last
              // row's scaled box a few px past that edge on hover, which
              // flipped overflow-y-auto's scrollbar on, ate ~15px of width,
              // and reflowed the whole wrap by a column.
              className="flex flex-col items-center gap-1.5 origin-bottom transition-transform hover:scale-105 rounded-xl focus-visible:outline focus-visible:outline-2"
              style={{ outlineColor: 'var(--accent)' }}>
              <div className="w-24 h-24 rounded-xl overflow-hidden p-1.5" style={{ background: 'var(--bg-raised)', border: '1px solid var(--border-md)' }}>
                <div className="w-full h-full rounded-lg overflow-hidden">
                  <FaceThumb url={p.keyframe_url} />
                </div>
              </div>
              <span className="text-[12px] font-mono" style={{ color: 'var(--text-secondary)' }}>
                {timeStr(p.start_time)} → {timeStr(p.end_time)}
              </span>
              {p.confidence != null && (
                <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>{Number(p.confidence).toFixed(2)}</span>
              )}
            </button>
          ))}
        </div>
      </div>
    </div>
  ), document.body)
}

function getSourceTags(segments) {
  if (!segments) return []
  const seen = new Set()
  segments.forEach(s=>s.sources?.forEach(src=>seen.add(src)))
  return [...seen]
}

function Spinner() {
  return (
    <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4l3-3-3-3v4a8 8 0 00-8 8h4z"/>
    </svg>
  )
}
