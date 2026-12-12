import { useMemo, useRef, useState } from 'react'
import { FFmpeg } from '@ffmpeg/ffmpeg'
import { toBlobURL } from '@ffmpeg/util'

type Source = { id: string; file: File; duration: number }
type Output = { id: string; name: string; url: string; size: number; source: string; part: number; total: number }
const CORE = 'https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/umd'

function timecode(value: number) {
  const s = Math.max(0, Math.floor(value))
  return `${String(Math.floor(s / 3600)).padStart(2, '0')}:${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
}
function safeName(name: string) { return name.replace(/\\.[^/.]+$/, '').replace(/[^a-z0-9-_]/gi, '_') }

export default function App() {
  const picker = useRef<HTMLInputElement>(null)
  const ffmpeg = useRef<FFmpeg | null>(null)
  const [sources, setSources] = useState<Source[]>([])
  const [outputs, setOutputs] = useState<Output[]>([])
  const [mode, setMode] = useState<'duration' | 'count'>('duration')
  const [splitSeconds, setSplitSeconds] = useState(60)
  const [splitCount, setSplitCount] = useState(5)
  const [ready, setReady] = useState(false)
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState(0)
  const [status, setStatus] = useState('Pilih video untuk mulai mengedit.')
  const [error, setError] = useState('')

  const totalDuration = useMemo(() => sources.reduce((sum, item) => sum + item.duration, 0), [sources])
  const totalSize = useMemo(() => sources.reduce((sum, item) => sum + item.file.size, 0), [sources])

  async function addFiles(list: FileList | null) {
    if (!list) return
    setError('')
    const accepted = Array.from(list).filter(file => file.type.startsWith('video/'))
    const measured: Source[] = []
    for (const file of accepted) {
      const url = URL.createObjectURL(file)
      const duration = await new Promise<number>(resolve => {
        const video = document.createElement('video')
        video.preload = 'metadata'
        video.onloadedmetadata = () => { URL.revokeObjectURL(url); resolve(Number.isFinite(video.duration) ? video.duration : 0) }
        video.onerror = () => { URL.revokeObjectURL(url); resolve(0) }
        video.src = url
      })
      if (duration > 0) measured.push({ id: crypto.randomUUID(), file, duration })
    }
    setSources(old => [...old, ...measured])
    if (!measured.length) setError('Tidak ada video yang dapat dibaca. Coba format MP4, MOV, atau WebM.')
    else setStatus(`${measured.length} video ditambahkan. Semua file tetap berada di perangkat.`)
  }

  async function loadEngine() {
    if (ffmpeg.current?.loaded) return ffmpeg.current
    const engine = new FFmpeg()
    engine.on('log', ({ message }) => {
      if (message.includes('frame=') || message.includes('time=')) setStatus('Mesin video sedang memproses klip…')
    })
    engine.on('progress', ({ progress: value }) => setProgress(Math.max(0, Math.min(100, Math.round(value * 100))))
    setStatus('Mengunduh mesin FFmpeg ke browser (sekali saja)…')
    await engine.load({
      coreURL: await toBlobURL(`${CORE}/ffmpeg-core.js`, 'text/javascript'),
      wasmURL: await toBlobURL(`${CORE}/ffmpeg-core.wasm`, 'application/wasm'),
    })
    ffmpeg.current = engine
    setReady(true)
    return engine
  }

  async function runSplit() {
    if (!sources.length || busy) return
    setBusy(true); setError(''); setProgress(0); setOutputs([])
    const created: Output[] = []
    try {
      const engine = await loadEngine()
      let completed = 0
      const totalJobs = sources.reduce((sum, source) => sum + (mode === 'duration' ? Math.ceil(source.duration / Math.max(1, splitSeconds)) : Math.max(1, Math.min(500, splitCount))), 0)
      for (let sourceIndex = 0; sourceIndex < sources.length; sourceIndex++) {
        const source = sources[sourceIndex]
        const inputName = `input_${sourceIndex}.${(source.file.name.split('.').pop() || 'mp4').replace(/[^a-z0-9]/gi, '')}`
        setStatus(`Memuat ${source.file.name} ke memori pemrosesan…`)
        await engine.writeFile(inputName, new Uint8Array(await source.file.arrayBuffer()))
        const count = mode === 'duration' ? Math.ceil(source.duration / Math.max(1, splitSeconds)) : Math.max(1, Math.min(500, splitCount))
        const length = mode === 'duration' ? Math.max(1, splitSeconds) : source.duration / count
        for (let part = 0; part < count; part++) {
          const start = part * length
          const duration = Math.min(length, source.duration - start)
          if (duration <= 0) continue
          const outputName = `${safeName(source.file.name)}_Part_${String(part + 1).padStart(2, '0')}.mp4`
          setStatus(`Video ${sourceIndex + 1}/${sources.length} · Membuat Part ${part + 1}/${count}`)
          setProgress(Math.round((completed / Math.max(1, totalJobs)) * 100))
          const exitCode = await engine.exec([
            '-ss', start.toFixed(3), '-i', inputName, '-t', duration.toFixed(3),
            '-map', '0:v:0', '-map', '0:a?', '-c:v', 'libx264', '-preset', 'ultrafast',
            '-crf', '23', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
            '-avoid_negative_ts', 'make_zero', outputName,
          ])
          if (exitCode !== 0) throw new Error(`FFmpeg gagal membuat ${outputName}. Coba video lebih pendek atau resolusi lebih rendah.`)
          const data = await engine.readFile(outputName)
          const blob = new Blob([data as Uint8Array<ArrayBuffer>], { type: 'video/mp4' })
          created.push({ id: crypto.randomUUID(), name: outputName, url: URL.createObjectURL(blob), size: blob.size, source: source.file.name, part: part + 1, total: count })
          setOutputs([...created])
          await engine.deleteFile(outputName)
          completed++
        }
        await engine.deleteFile(inputName)
      }
      setProgress(100)
      setStatus(`Selesai! ${created.length} klip berhasil dibuat. Unduh satu per satu dari daftar hasil.`)
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Terjadi kesalahan saat memproses video.'
      setError(message)
      setStatus('Pemrosesan berhenti. Hasil yang sudah selesai tetap tersedia di bawah.')
    } finally {
      setBusy(false)
    }
  }

  function clearAll() {
    if (busy) return
    outputs.forEach(item => URL.revokeObjectURL(item.url))
    sources.forEach(item => { /* source files are owned by the browser input */ void item })
    setOutputs([]); setSources([]); setProgress(0); setError('')
    if (picker.current) picker.current.value = ''
    setStatus('Pilih video untuk mulai mengedit.')
  }

  return <main className="app-shell">
    <header className="topbar">
      <a className="brand" href="./"><span className="brand-mark">▶</span><span>AutoSplit<span className="brand-ai"> AI</span><small>LOCAL VIDEO STUDIO</small></span></a>
      <span className="local-pill"><i /> 100% LOKAL</span>
    </header>
    <section className="hero">
      <div className="eyebrow">VIDEO EDITOR UNTUK ANDROID</div>
      <h1>Potong video.<br/><em>Jadi lebih banyak.</em></h1>
      <p>Split video otomatis sesuai durasi pilihan. Semua pemrosesan dilakukan di browser perangkat Anda.</p>
      <div className="hero-tags"><span>✦ Tanpa upload</span><span>✦ Tanpa API key</span><span>✦ MP4 HD</span></div>
    </section>
    <section className="workspace">
      <div className="section-heading"><div><span className="step">01</span><h2>Video sumber</h2></div><span className="muted">{sources.length} video dipilih</span></div>
      <button className="dropzone" onClick={() => picker.current?.click()} disabled={busy}>
        <span className="upload-icon">↑</span><strong>Pilih video dari perangkat</strong><span>MP4, MOV, WebM · Bisa pilih beberapa file</span>
        <span className="browse-btn">Buka galeri</span>
      </button>
      <input ref={picker} hidden type="file" accept="video/*" multiple onChange={event => addFiles(event.target.files)} />
      {sources.length > 0 && <div className="source-list">{sources.map((source, index) => <div className="source-row" key={source.id}><span className="file-icon">▣</span><div className="file-info"><strong>{source.file.name}</strong><small>{timecode(source.duration)} · {(source.file.size / 1024 / 1024).toFixed(1)} MB</small></div><span className="file-index">{String(index + 1).padStart(2, '0')}</span><button className="remove" onClick={() => setSources(old => old.filter(item => item.id !== source.id))} disabled={busy} aria-label="Hapus video">×</button></div>)}
      <div className="totals"><span>Total durasi <b>{timecode(totalDuration)}</b></span><span>Ukuran <b>{(totalSize / 1024 / 1024).toFixed(1)} MB</b></span></div></div>}
    </section>
    <section className="workspace">
      <div className="section-heading"><div><span className="step">02</span><h2>Atur Auto Split</h2></div><span className="muted">Klip berurutan</span></div>
      <div className="mode-switch"><button className={mode === 'duration' ? 'active' : ''} onClick={() => setMode('duration')}>Per durasi</button><button className={mode === 'count' ? 'active' : ''} onClick={() => setMode('count')}>Jumlah klip</button></div>
      {mode === 'duration' ? <div className="settings-card"><label>Durasi setiap klip</label><div className="duration-options">{[15,30,60,90,120].map(value => <button key={value} className={splitSeconds === value ? 'chosen' : ''} onClick={() => setSplitSeconds(value)}>{value}<small>detik</small></button>)}</div><div className="custom-field"><span>Atau isi durasi sendiri (detik)</span><input type="number" min="1" max="3600" value={splitSeconds} onChange={event => setSplitSeconds(Math.max(1, Math.min(3600, Number(event.target.value) || 1)))}/></div></div> : <div className="settings-card"><label>Jumlah klip per video</label><div className="count-control"><button onClick={() => setSplitCount(Math.max(1, splitCount - 1))}>−</button><strong>{splitCount}</strong><button onClick={() => setSplitCount(Math.min(500, splitCount + 1))}>+</button></div><small className="hint">Durasi dibagi rata. Maksimal 500 klip per video.</small></div>}
      <div className="output-note"><span>✦</span><p>Nama file dibuat otomatis: <b>NamaVideo_Part_01.mp4</b>, Part 02, dan seterusnya. Klip terakhir menyesuaikan sisa durasi.</p></div>
      <button className="primary-btn" onClick={runSplit} disabled={!sources.length || busy}>{busy ? <><span className="spinner"/> Memproses…</> : <>▶ &nbsp; Mulai Auto Split</>}</button>
      <div className="engine-status"><span className={ready ? 'status-dot ready' : 'status-dot'} />{ready ? 'Mesin video siap di perangkat' : 'Mesin video akan dimuat saat pertama digunakan'}</div>
      {(busy || progress > 0) && <div className="progress-wrap"><div className="progress-label"><span>{status}</span><b>{progress}%</b></div><div className="progress-track"><div style={{width: progress + '%'}}/></div></div>}
      {error && <div className="error-box">{error}</div>}
      {!error && <p className="status-message">{status}</p>}
    </section>
    {outputs.length > 0 && <section className="workspace results">
      <div className="section-heading"><div><span className="step">03</span><h2>Hasil split</h2></div><span className="result-count">{outputs.length} klip</span></div>
      {outputs.map(output => <div className="result-row" key={output.id}><div className="result-play">▶</div><div className="file-info"><strong>{output.name}</strong><small>{output.source} · Part {output.part}/{output.total} · {(output.size / 1024 / 1024).toFixed(1)} MB</small></div><a className="download-btn" href={output.url} download={output.name} aria-label={'Unduh ' + output.name}>↓</a></div>)}
      <p className="hint">Simpan setiap klip ke perangkat. Untuk menjaga penggunaan RAM, hasil dibuat dan diunduh secara bertahap.</p>
    </section>}
    <section className="features">
      <div><span>01</span><strong>Split berurutan</strong><small>Durasi custom atau jumlah klip.</small></div>
      <div><span>02</span><strong>Batch video</strong><small>Antrean diproses satu per satu.</small></div>
      <div><span>03</span><strong>Privasi lokal</strong><small>File tidak dikirim ke server.</small></div>
    </section>
    <footer><span>AutoSplit AI <b>v0.1.0</b></span><span>Made for creators · On-device processing</span></footer>
  </main>
}