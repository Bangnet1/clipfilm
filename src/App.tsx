import { useEffect, useMemo, useRef, useState } from 'react'
import { FFmpeg } from '@ffmpeg/ffmpeg'
import { pipeline } from '@huggingface/transformers'

type Source = { id: string; file: File; duration: number; width: number; height: number }
type Output = { id: string; name: string; url: string; size: number; source: string; part: number; total: number; kind?: 'video' | 'subtitle' }
type SubtitleCue = { start: number; end: number; text: string }
type WebCodecsStatus = 'checking' | 'supported' | 'unsupported' | 'error'
let whisperPipeline: any = null
const subtitleCache = new Map<string, SubtitleCue[]>()

function timecode(value: number) {
  const s = Math.max(0, Math.floor(value))
  return `${String(Math.floor(s / 3600)).padStart(2, '0')}:${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
}
function safeName(name: string) { return name.replace(/\.[^/.]+$/, '').replace(/[^a-z0-9-_]/gi, '_') }


function crc32(bytes: Uint8Array) {
  let crc = 0xffffffff
  for (let i = 0; i < bytes.length; i++) {
    crc ^= bytes[i]
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0)
  }
  return (crc ^ 0xffffffff) >>> 0
}
async function buildZip(files: Output[], onProgress?: (percent: number, current: number, total: number) => void) {
  const encoder = new TextEncoder()
  const localParts: Uint8Array[] = []
  const centralParts: Uint8Array[] = []
  const usedNames = new Set<string>()
  let offset = 0
  const now = new Date()
  const totalBytes = files.reduce((sum, file) => sum + file.size, 0)
  let processedBytes = 0
  onProgress?.(0, 0, totalBytes)
  const dosTime = (now.getHours() << 11) | (now.getMinutes() << 5) | Math.floor(now.getSeconds() / 2)
  const dosDate = ((Math.max(1980, now.getFullYear()) - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate()
  const put16 = (view: DataView, at: number, value: number) => view.setUint16(at, value, true)
  const put32 = (view: DataView, at: number, value: number) => view.setUint32(at, value >>> 0, true)
  for (const file of files) {
    const folder = safeName(file.source) || 'Video'
    const dot = file.name.lastIndexOf('.')
    const stem = dot > 0 ? file.name.slice(0, dot) : file.name
    const ext = dot > 0 ? file.name.slice(dot) : ''
    let path = folder + '/' + file.name
    let duplicate = 2
    while (usedNames.has(path.toLowerCase())) path = folder + '/' + stem + '_' + duplicate++ + ext
    usedNames.add(path.toLowerCase())
    const nameBytes = encoder.encode(path)
    const data = new Uint8Array(await (await fetch(file.url)).arrayBuffer())
    processedBytes += data.length
    onProgress?.(totalBytes ? Math.min(99, Math.round(processedBytes / totalBytes * 100)) : 99, processedBytes, totalBytes)
    const crc = crc32(data)
    const local = new Uint8Array(30 + nameBytes.length)
    const lv = new DataView(local.buffer)
    put32(lv, 0, 0x04034b50); put16(lv, 4, 20); put16(lv, 6, 0x0800)
    put16(lv, 8, 0); put16(lv, 10, dosTime); put16(lv, 12, dosDate)
    put32(lv, 14, crc); put32(lv, 18, data.length); put32(lv, 22, data.length)
    put16(lv, 26, nameBytes.length); put16(lv, 28, 0); local.set(nameBytes, 30)
    localParts.push(local, data)
    const central = new Uint8Array(46 + nameBytes.length)
    const cv = new DataView(central.buffer)
    put32(cv, 0, 0x02014b50); put16(cv, 4, 20); put16(cv, 6, 20)
    put16(cv, 8, 0x0800); put16(cv, 10, 0)
    put16(cv, 12, dosTime); put16(cv, 14, dosDate)
    put32(cv, 16, crc); put32(cv, 20, data.length); put32(cv, 24, data.length)
    put16(cv, 28, nameBytes.length); put16(cv, 30, 0); put16(cv, 32, 0)
    put16(cv, 34, 0); put16(cv, 36, 0); put32(cv, 38, 0); put32(cv, 42, offset)
    central.set(nameBytes, 46); centralParts.push(central)
    offset += local.length + data.length
  }
  const centralSize = centralParts.reduce((sum, part) => sum + part.length, 0)
  const end = new Uint8Array(22)
  const ev = new DataView(end.buffer)
  put32(ev, 0, 0x06054b50); put16(ev, 4, 0); put16(ev, 6, 0)
  put16(ev, 8, files.length); put16(ev, 10, files.length)
  put32(ev, 12, centralSize); put32(ev, 16, offset); put16(ev, 20, 0)
  const archive = new Blob([...localParts, ...centralParts, end], { type: 'application/zip' })
  onProgress?.(100, totalBytes, totalBytes)
  return archive
}

export default function App() {
  const picker = useRef<HTMLInputElement>(null)
  const captionPicker = useRef<HTMLInputElement>(null)
  const ffmpeg = useRef<FFmpeg | null>(null)
  const outputUrls = useRef<Set<string>>(new Set())
  const cancelRequested = useRef(false)
  const [sources, setSources] = useState<Source[]>([])
  const [captionFiles, setCaptionFiles] = useState<File[]>([])
  const [captionResults, setCaptionResults] = useState<Array<{file:File;cues:SubtitleCue[]}>>([])
  const [captionBusy, setCaptionBusy] = useState(false)
  const [captionStatus, setCaptionStatus] = useState('Pilih video untuk membuat caption tanpa melakukan split.')
  const [captionError, setCaptionError] = useState('')
  const [outputs, setOutputs] = useState<Output[]>([])
  const [previewOutput, setPreviewOutput] = useState<Output | null>(null)
  const [selectedOutputIds, setSelectedOutputIds] = useState<string[]>([])
  const [zipBusy, setZipBusy] = useState(false)
  const [zipProgress, setZipProgress] = useState(0)
  const [zipProgressBytes, setZipProgressBytes] = useState(0)
  const [zipTotalBytes, setZipTotalBytes] = useState(0)
  const [zipError, setZipError] = useState('')
  const [mode, setMode] = useState<'duration' | 'count'>('duration')
  const [splitSeconds, setSplitSeconds] = useState(60)
  const [splitCount, setSplitCount] = useState(5)
  const [renderMode, setRenderMode] = useState<'fast' | 'precise'>('fast')
  const [exportQuality, setExportQuality] = useState<'original' | '480' | '720' | '1080'>('original')
  const qualityHeight = exportQuality === 'original' ? null : Number(exportQuality)
  const qualityCrf = exportQuality === '1080' ? '20' : exportQuality === '480' ? '26' : '23'
  const [ready, setReady] = useState(false)
  const [webCodecsStatus, setWebCodecsStatus] = useState<WebCodecsStatus>('checking')
  const deviceProfile = useMemo(() => {
    const nav = navigator as Navigator & { deviceMemory?: number }
    // Browser APIs expose coarse estimates and may be unavailable on some Android browsers.
    const memory = typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null
    const cores = navigator.hardwareConcurrency || null
    const tier = (memory !== null && memory <= 2) || (cores !== null && cores <= 4)
      ? 'hemat'
      : memory !== null && cores !== null && memory >= 8 && cores >= 8
        ? 'tinggi'
        : 'standar'
    return {
      memory,
      cores,
      tier,
      label: tier === 'hemat' ? 'Perangkat hemat' : tier === 'tinggi' ? 'Perangkat bertenaga' : 'Perangkat standar',
    }
  }, [])
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState(0)
  const [completedJobs, setCompletedJobs] = useState(0)
  const [totalJobsState, setTotalJobsState] = useState(0)
  const progressContext = useRef({ completed: 0, total: 0 })
  const [status, setStatus] = useState('Pilih video untuk mulai mengedit.')
  const [etaSeconds, setEtaSeconds] = useState<number | null>(null)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const processStartedAt = useRef<number | null>(null)
  const etaDeadline = useRef<number | null>(null)
  const stageStarted = useRef<number>(0)
  const stageEstimate = useRef<number>(0)
  const [error, setError] = useState('')
  const [includeSubtitles, setIncludeSubtitles] = useState(false)
  const needsEncoding = renderMode === 'precise' || exportQuality !== 'original' || includeSubtitles
  const [subtitleTemplate, setSubtitleTemplate] = useState<'classic' | 'clean' | 'bold' | 'box'>('classic')
  const [subtitleFont, setSubtitleFont] = useState<'sans' | 'serif' | 'mono' | 'rounded'>('sans')
  const [subtitleSize, setSubtitleSize] = useState(42)
  const [subtitleAnimation, setSubtitleAnimation] = useState<'none' | 'fade' | 'pop'>('fade')
  const [subtitlePosition, setSubtitlePosition] = useState<'top' | 'middle' | 'bottom'>('bottom')
  const [subtitlePreviewText, setSubtitlePreviewText] = useState('Ini contoh tampilan subtitle pada video Anda.')
  const [subtitlePreviewFormat, setSubtitlePreviewFormat] = useState<'landscape' | 'portrait'>('landscape')

  function setStage(message: string, estimateSeconds: number | null = null) {
    setStatus(message)
    stageStarted.current = Date.now()
    stageEstimate.current = estimateSeconds || 0
    etaDeadline.current = estimateSeconds && estimateSeconds > 0 ? Date.now() + estimateSeconds * 1000 : null
    setEtaSeconds(estimateSeconds && estimateSeconds > 0 ? estimateSeconds : null)
  }

  useEffect(() => {
    let active = true
    const probeWebCodecs = async () => {
      try {
        const encoder = window.VideoEncoder
        if (!encoder) {
          if (active) setWebCodecsStatus('unsupported')
          return
        }
        const result = await encoder.isConfigSupported({
          codec: 'avc1.42001f',
          width: 1280,
          height: 720,
          bitrate: 2_500_000,
          framerate: 30,
          hardwareAcceleration: 'prefer-hardware',
        })
        if (active) setWebCodecsStatus(result.supported ? 'supported' : 'unsupported')
      } catch {
        if (active) setWebCodecsStatus('error')
      }
    }
    void probeWebCodecs()
    const timer = window.setInterval(() => {
      if (etaDeadline.current) setEtaSeconds(Math.max(0, Math.ceil((etaDeadline.current - Date.now()) / 1000)))
      if (processStartedAt.current !== null) setElapsedSeconds(Math.floor((Date.now() - processStartedAt.current) / 1000))
    }, 1000)
    return () => {
      active = false
      window.clearInterval(timer)
      outputUrls.current.forEach(url => URL.revokeObjectURL(url))
      outputUrls.current.clear()
    }
  }, [])

  function formatElapsed(seconds: number) {
    const value = Math.max(0, seconds)
    const hours = Math.floor(value / 3600)
    const minutes = Math.floor((value % 3600) / 60)
    const rest = value % 60
    return hours > 0 ? `${hours}j ${minutes}m ${rest}d` : minutes > 0 ? `${minutes}m ${rest}d` : `${rest} detik`
  }

  function formatEta(seconds: number) {
    const value = Math.max(0, seconds)
    if (value < 60) return `${value} detik`
    const minutes = Math.floor(value / 60)
    const rest = value % 60
    return rest ? `${minutes} menit ${rest} detik` : `${minutes} menit`
  }

  const totalDuration = useMemo(() => sources.reduce((sum, item) => sum + item.duration, 0), [sources])
  const totalSize = useMemo(() => sources.reduce((sum, item) => sum + item.file.size, 0), [sources])

  async function addFiles(list: FileList | null) {
    if (!list) return
    setError('')
    const accepted = Array.from(list).filter(file => file.type.startsWith('video/'))
    const measured: Source[] = []
    const memoryBytes = (deviceProfile.memory ?? 4) * 1024 * 1024 * 1024
    const safeFileLimit = deviceProfile.tier === 'hemat' ? 350 : deviceProfile.tier === 'tinggi' ? 800 : 650
    const safeTotalLimit = Math.max(200, Math.min(safeFileLimit, Math.floor(memoryBytes / (1024 * 1024 * 3.5))))
    for (const file of accepted) {
      try {
        if (file.size > safeTotalLimit * 1024 * 1024) {
          setError(`Video ${file.name} berukuran ${(file.size / 1024 / 1024).toFixed(0)} MB. Batas aman perkiraan perangkat ini ${safeTotalLimit} MB agar tab tidak kehabisan memori. Coba kompres video atau pilih file yang lebih kecil.`)
          continue
        }
        // Android document providers can revoke the original file handle later.
        // Copy bytes immediately while the picker grant is still active.
        setStatus('Menyalin video ke memori aplikasi: ' + file.name + '…')
        const url = URL.createObjectURL(file)
        const metadata = await new Promise<{ duration: number; width: number; height: number }>(resolve => {
          const video = document.createElement('video')
          video.preload = 'metadata'
          video.onloadedmetadata = () => {
            URL.revokeObjectURL(url)
            resolve({ duration: Number.isFinite(video.duration) ? video.duration : 0, width: video.videoWidth || 1280, height: video.videoHeight || 720 })
          }
          video.onerror = () => { URL.revokeObjectURL(url); resolve({ duration: 0, width: 1280, height: 720 }) }
          video.src = url
        })
        if (metadata.duration > 0) measured.push({ id: crypto.randomUUID(), file, duration: metadata.duration, width: metadata.width, height: metadata.height })
        else setError('Video tidak dapat dibaca atau durasinya tidak terdeteksi: ' + file.name)
      } catch (err) {
        setError('Gagal membaca video saat dipilih: ' + file.name + '. ' + (err instanceof Error ? err.message : String(err)))
      }
    }
    const existingBytes = sources.reduce((sum, item) => sum + item.file.size, 0)
    const incomingBytes = measured.reduce((sum, item) => sum + item.file.size, 0)
    if (existingBytes + incomingBytes > safeTotalLimit * 1024 * 1024) {
      setError(`Total video melebihi batas aman sekitar ${safeTotalLimit} MB untuk perangkat ini. Tambahkan dan proses video secara bertahap.`)
      return
    }
    setSources(old => [...old, ...measured])
    if (!measured.length) setError('Tidak ada video yang dapat dibaca atau semua file melewati batas aman memori. Coba MP4 atau video yang lebih kecil.')
    else setStatus(`${measured.length} video ditambahkan. File akan dimuat satu per satu saat diproses.`)
  }

  async function loadEngine() {
    if (ffmpeg.current?.loaded) return ffmpeg.current
    const engine = new FFmpeg()
    engine.on('log', ({ message }) => {
      if (message.includes('frame=') || message.includes('time=')) setStatus('Mesin video sedang memproses klip…')
    })
    engine.on('progress', ({ progress: value }) => {
      const context = progressContext.current
      if (!context.total) return
      const overall = ((context.completed + Math.max(0, Math.min(1, value))) / context.total) * 100
      setProgress(Math.max(0, Math.min(99, Math.round(overall))))
    })
    setStage('Memuat mesin FFmpeg lokal dari server aplikasi…', 25)
    try {
      setStage('Memuat mesin video dari server aplikasi…', 20)
      const assetBase = new URL(`${import.meta.env.BASE_URL}ffmpeg/`, window.location.href)
      const coreURL = new URL('ffmpeg-core.js', assetBase).href
      const wasmURL = new URL('ffmpeg-core.wasm', assetBase).href
      const [coreCheck, wasmCheck] = await Promise.all([
        fetch(coreURL, { cache: 'no-store' }),
        fetch(wasmURL, { method: 'HEAD', cache: 'no-store' }),
      ])
      if (!coreCheck.ok) throw new Error(`FFmpeg core tidak dapat diakses (HTTP ${coreCheck.status}): ${coreURL}`)
      if (!wasmCheck.ok) throw new Error(`FFmpeg WASM tidak dapat diakses (HTTP ${wasmCheck.status}): ${wasmURL}`)
      const coreType = coreCheck.headers.get('content-type') || ''
      if (!coreType.includes('javascript') && !coreType.includes('ecmascript')) throw new Error(`Tipe file FFmpeg core tidak sesuai: ${coreType || 'tidak diketahui'}`)
      const classWorkerURL = new URL('worker/worker.js', assetBase).href
      setStage('Menyiapkan Web Worker FFmpeg…', 20)
      let loadTimer: number | undefined
      try {
        await Promise.race([
          engine.load({ classWorkerURL, coreURL, wasmURL }),
          new Promise<never>((_, reject) => {
            loadTimer = window.setTimeout(() => reject(new Error('FFmpeg tidak merespons setelah 90 detik. Periksa apakah browser mengizinkan Web Worker dan apakah aset FFmpeg berhasil dimuat.')), 90000)
          }),
        ])
      } finally {
        if (loadTimer !== undefined) window.clearTimeout(loadTimer)
      }
      ffmpeg.current = engine
      setReady(true)
      return engine
    } catch (err) {
      try { engine.terminate() } catch {}
      throw new Error('Gagal memuat FFmpeg. ' + (err instanceof Error ? err.message : String(err)))
    }
  }

  async function makeSubtitlePng(text: string, width: number, height: number): Promise<Uint8Array<ArrayBuffer>> {
    const scale = Math.min(1, 1280 / width)
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(320, Math.round(width * scale))
    canvas.height = Math.max(90, Math.round(height * scale * 0.22))
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Canvas subtitle tidak tersedia di browser ini.')
    const fontSize = Math.max(18, Math.round(subtitleSize * scale))
    const family = subtitleFont === 'serif' ? 'Georgia, serif' : subtitleFont === 'mono' ? 'monospace' : subtitleFont === 'rounded' ? 'Trebuchet MS, sans-serif' : 'Arial, sans-serif'
    const bold = subtitleTemplate === 'bold' || subtitleTemplate === 'classic' ? '700' : '600'
    ctx.font = `${bold} ${fontSize}px ${family}`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    const words = text.trim().split(/\s+/)
    const maxWidth = canvas.width * 0.9
    const lines: string[] = []
    let line = ''
    for (const word of words) {
      const next = line ? line + ' ' + word : word
      if (ctx.measureText(next).width > maxWidth && line) { lines.push(line); line = word } else line = next
    }
    if (line) lines.push(line)
    const lineHeight = Math.round(fontSize * 1.22)
    const contentHeight = lines.length * lineHeight
    const padX = subtitleTemplate === 'box' ? Math.round(fontSize * 0.55) : Math.round(fontSize * 0.18)
    const padY = subtitleTemplate === 'box' ? Math.round(fontSize * 0.3) : Math.round(fontSize * 0.14)
    const boxW = Math.min(canvas.width - 16, Math.max(...lines.map(value => ctx.measureText(value).width)) + padX * 2)
    const boxH = contentHeight + padY * 2
    const x = (canvas.width - boxW) / 2
    const y = (canvas.height - boxH) / 2
    if (subtitleTemplate === 'box') {
      ctx.fillStyle = 'rgba(5,10,18,.78)'
      ctx.beginPath()
      ctx.roundRect(x, y, boxW, boxH, Math.round(fontSize * .22))
      ctx.fill()
    }
    ctx.fillStyle = '#ffffff'
    ctx.strokeStyle = subtitleTemplate === 'clean' ? 'rgba(0,0,0,.65)' : '#080d16'
    ctx.lineWidth = subtitleTemplate === 'clean' ? Math.max(2, fontSize * .07) : Math.max(3, fontSize * .11)
    ctx.lineJoin = 'round'
    if (subtitleTemplate !== 'box') ctx.shadowColor = 'rgba(0,0,0,.8)', ctx.shadowBlur = fontSize * .22, ctx.shadowOffsetY = 2
    lines.forEach((value, index) => {
      const ty = y + padY + lineHeight * (index + .5)
      ctx.strokeText(value, canvas.width / 2, ty, maxWidth)
      ctx.fillText(value, canvas.width / 2, ty, maxWidth)
    })
    const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error('Gagal membuat gambar subtitle.')), 'image/png'))
    return new Uint8Array(await blob.arrayBuffer()) as Uint8Array<ArrayBuffer>
  }

  async function burnSubtitles(engine: FFmpeg, inputName: string, outputName: string, source: Source, start: number, duration: number, cues: SubtitleCue[]): Promise<boolean> {
    const active = cues.filter(cue => cue.end > start && cue.start < start + duration)
    if (!active.length) return false
    const args: string[] = ['-i', inputName]
    const overlays: string[] = []
    const imageNames: string[] = []
    try {
      for (let index = 0; index < active.length; index++) {
        const cue = active[index]
        const localStart = Math.max(0, cue.start - start)
        const localEnd = Math.min(duration, cue.end - start)
        const cueDuration = Math.max(0.1, localEnd - localStart)
        const imageName = `subtitle_${index}.png`
        imageNames.push(imageName)
        await engine.writeFile(imageName, await makeSubtitlePng(cue.text, source.width, source.height))
        // One still frame per second is enough: overlay repeats the latest frame over the video.
        // Limit each image input to its cue duration instead of decoding it for the whole clip.
        args.push('-loop', '1', '-framerate', '1', '-t', cueDuration.toFixed(3), '-i', imageName)
        const inputLabel = `[${index + 1}:v]`
        const outputLabel = `[sub${index}]`
        const y = subtitlePosition === 'top' ? 'H*0.08' : subtitlePosition === 'middle' ? '(H-h)/2' : 'H-h-H*0.07'
        let filter = `${inputLabel}format=rgba`
        if (subtitleAnimation === 'fade') filter += ',fade=t=in:st=0:d=0.18:alpha=1,fade=t=out:st=' + Math.max(0, cueDuration - 0.18).toFixed(3) + ':d=0.18:alpha=1'
        if (subtitleAnimation === 'pop') filter += `,scale=w='iw*(0.88+0.12*min(1,t/0.18))':h='ih*(0.88+0.12*min(1,t/0.18))':eval=frame`
        filter += `,setpts=PTS+${localStart.toFixed(3)}/TB[ov${index}];${index === 0 ? '[0:v]' : `[sub${index - 1}]`}[ov${index}]overlay=x=(W-w)/2:y=${y}:enable='between(t,${localStart.toFixed(3)},${localEnd.toFixed(3)})':eof_action=pass:repeatlast=0${outputLabel}`
        overlays.push(filter)
      }
      let graph = overlays.join(';')
      const finalLabel = `[sub${active.length - 1}]`
      if (qualityHeight) graph += `; ${finalLabel}scale=w='trunc(iw*min(1,${qualityHeight}/ih)/2)*2':h='trunc(ih*min(1,${qualityHeight}/ih)/2)*2'[vout]`
      args.push('-filter_complex', graph, '-map', qualityHeight ? '[vout]' : finalLabel, '-map', '0:a?', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', qualityCrf, '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', outputName)
      const code = await engine.exec(args)
      if (code !== 0) throw new Error('Gagal menempelkan subtitle. Periksa format video atau kurangi jumlah segmen subtitle.')
      return true
    } finally {
      for (const imageName of imageNames) await engine.deleteFile(imageName).catch(() => {})
    }
  }


  async function transcribeSource(source: Source, engine: FFmpeg, inputName: string, onStatus?: (message: string) => void): Promise<SubtitleCue[]> {
    const cached = subtitleCache.get(source.id)
    if (cached) { onStatus?.('Menggunakan hasil transkripsi yang tersimpan…'); return cached }
    const audioName = 'audio_' + source.id + '.wav'
    try {
      onStatus?.('Mengekstrak audio dari ' + source.file.name + '… (estimasi berdasarkan durasi video)')
      const exitCode = await engine.exec(['-i', inputName, '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', '-f', 'wav', audioName])
      if (exitCode !== 0) throw new Error('FFmpeg tidak dapat mengekstrak audio. Pastikan video memiliki audio dan formatnya didukung.')
      const wav = await engine.readFile(audioName) as Uint8Array
      const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength)
      let offset = 12
      while (offset + 8 <= wav.byteLength) {
        const chunkId = String.fromCharCode(wav[offset], wav[offset + 1], wav[offset + 2], wav[offset + 3])
        const chunkSize = view.getUint32(offset + 4, true)
        if (chunkId === 'data') { offset += 8; break }
        offset += 8 + chunkSize + (chunkSize % 2)
      }
      const sampleCount = Math.max(0, Math.floor((wav.byteLength - offset) / 2))
      if (!sampleCount) throw new Error('Audio kosong atau tidak terbaca.')
      const audio = new Float32Array(sampleCount)
      for (let i = 0; i < sampleCount; i++) audio[i] = view.getInt16(offset + i * 2, true) / 32768
      onStatus?.('Memuat model Whisper lokal (pertama kali perlu unduhan model)…')
      if (!whisperPipeline) whisperPipeline = await pipeline('automatic-speech-recognition', 'onnx-community/whisper-tiny', { device: 'wasm', dtype: 'q8' })
      onStatus?.('Whisper mengenali ucapan Bahasa Indonesia…')
      const result = await whisperPipeline(audio, { language: 'indonesian', task: 'transcribe', return_timestamps: 'chunk', chunk_length_s: 30, stride_length_s: 5 }) as { text?: string; chunks?: Array<{ timestamp?: [number | null, number | null]; text: string }> }
      const chunks = (result.chunks || []).filter(chunk => chunk.text?.trim())
      const cues: SubtitleCue[] = chunks.map((chunk, index) => {
        const start = Math.max(0, Number(chunk.timestamp?.[0] ?? index * 5))
        return { start, end: Math.max(start + 0.5, Number(chunk.timestamp?.[1] ?? Math.min(source.duration, (index + 1) * 5))), text: chunk.text.trim() }
      })
      if (!cues.length && result.text?.trim()) cues.push({ start: 0, end: source.duration, text: result.text.trim() })
      if (!cues.length) throw new Error('Whisper tidak menemukan ucapan. Coba video dengan suara yang lebih jelas.')
      subtitleCache.set(source.id, cues)
      return cues
    } finally {
      try { await engine.deleteFile(audioName) } catch {}
    }
  }

  function srtTimestamp(value: number) {
    const ms = Math.max(0, Math.floor(value * 1000))
    const hours = Math.floor(ms / 3600000)
    const minutes = Math.floor((ms % 3600000) / 60000)
    const seconds = Math.floor((ms % 60000) / 1000)
    const millis = ms % 1000
    return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')},${String(millis).padStart(3, '0')}`
  }

  async function generateStandaloneCaption() {
    if (!captionFiles.length || captionBusy || busy) return
    setCaptionBusy(true); setCaptionError(''); setCaptionResults([])
    const completed: Array<{file:File;cues:SubtitleCue[]}> = []
    try {
      const maxBytes = (deviceProfile.tier === 'hemat' ? 350 : 650) * 1024 * 1024
      const oversized = captionFiles.filter(file => file.size > maxBytes)
      if (oversized.length) throw new Error('Batas aman perkiraan ' + Math.round(maxBytes / 1024 / 1024) + ' MB. File terlalu besar: ' + oversized.map(file => file.name).join(', '))
      const engine = await loadEngine()
      for (let index = 0; index < captionFiles.length; index++) {
        const file = captionFiles[index], id = crypto.randomUUID()
        const ext = (file.name.split('.').pop() || 'mp4').replace(/[^a-z0-9]/gi, '')
        const inputName = 'caption_' + id + '.' + ext
        try {
          setCaptionStatus('Video ' + (index + 1) + '/' + captionFiles.length + ': memuat ' + file.name)
          const bytes = new Uint8Array(await file.arrayBuffer())
          await engine.writeFile(inputName, bytes); bytes.fill(0)
          let logText = ''
          const capture = ({message}:{message:string}) => { logText += message + '\n' }
          engine.on('log', capture)
          try { await engine.exec(['-i', inputName]) } catch {}
          finally { engine.off('log', capture) }
          const match = logText.match(/Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/)
          if (!match) throw new Error('FFmpeg tidak dapat membaca durasi/codec ' + file.name + '. Coba MP4 H.264 dengan audio.')
          const duration = Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3])
          const source: Source = { id, file, duration, width: 1280, height: 720 }
          const cues = await transcribeSource(source, engine, inputName, message => setCaptionStatus('Video ' + (index + 1) + '/' + captionFiles.length + ' · ' + message))
          completed.push({file,cues}); setCaptionResults([...completed])
        } finally { await engine.deleteFile(inputName).catch(() => {}) }
      }
      setCaptionStatus('Selesai: ' + completed.length + ' video berhasil dibuat caption.')
    } catch (err) {
      setCaptionError(err instanceof Error ? err.message : 'Gagal membuat caption otomatis.')
      setCaptionStatus('Proses berhenti. Hasil video yang sudah selesai tetap tersedia.')
    } finally { setCaptionBusy(false) }
  }

  function downloadStandaloneSrt() {
    captionResults.forEach(({file,cues}) => {
      const content = cues.map((cue,index) => (index + 1) + '\n' + srtTimestamp(cue.start) + ' --> ' + srtTimestamp(cue.end) + '\n' + cue.text.trim() + '\n').join('\n')
      const url = URL.createObjectURL(new Blob([content], {type:'text/plain;charset=utf-8'}))
      const anchor = document.createElement('a'); anchor.href=url; anchor.download=safeName(file.name)+'.srt'
      document.body.appendChild(anchor); anchor.click(); anchor.remove(); window.setTimeout(() => URL.revokeObjectURL(url),30000)
    })
  }

  function removeOutputs(ids: string[]) {
    if (!ids.length) return
    const removing = new Set(ids)
    const removed = outputs.filter(item => removing.has(item.id))
    removed.forEach(item => {
      URL.revokeObjectURL(item.url)
      outputUrls.current.delete(item.url)
    })
    setOutputs(old => old.filter(item => !removing.has(item.id)))
    setSelectedOutputIds(old => old.filter(id => !removing.has(id)))
    setPreviewOutput(current => current && removing.has(current.id) ? null : current)
    setZipError('')
  }

  async function downloadZip(items: Output[], label: string) {
    if (!items.length || zipBusy) return
    setZipBusy(true); setZipError(''); setZipProgress(0)
    const totalBytes = items.reduce((sum, item) => sum + item.size, 0)
    setZipTotalBytes(totalBytes); setZipProgressBytes(0)
    try {
      const zip = await buildZip(items, (percent, current) => { setZipProgress(percent); setZipProgressBytes(current) })
      const url = URL.createObjectURL(zip)
      const anchor = document.createElement('a')
      anchor.href = url
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
      anchor.download = 'AutoSplit-AI-' + label + '-' + stamp + '.zip'
      document.body.appendChild(anchor); anchor.click(); anchor.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
    } catch (err) {
      setZipError(err instanceof Error ? err.message : 'ZIP gagal dibuat. Coba unduh klip satu per satu.')
    } finally {
      setZipBusy(false)
    }
  }

  async function runSplit() {
    if (!sources.length || busy || captionBusy) return
    cancelRequested.current = false
    setBusy(true); setError(''); setProgress(0); setElapsedSeconds(0); processStartedAt.current = Date.now()
    outputUrls.current.forEach(url => URL.revokeObjectURL(url))
    outputUrls.current.clear()
    setOutputs([]); setSelectedOutputIds([]); setZipError('')
    const deviceFactor = deviceProfile.tier === 'hemat' ? 1.8 : deviceProfile.tier === 'tinggi' ? 0.8 : 1
    setStage('Menyiapkan antrean video…', Math.max(10, Math.ceil(totalDuration * (includeSubtitles ? 2.5 : renderMode === 'fast' ? 0.08 : 1.2) * deviceFactor)))
    const created: Output[] = []
    const totalJobs = sources.reduce((sum, source) => sum + (mode === 'duration' ? Math.ceil(source.duration / Math.max(1, splitSeconds)) : Math.max(1, Math.min(500, splitCount))), 0)
    let completed = 0
    progressContext.current = { completed: 0, total: Math.max(1, totalJobs) }
    setCompletedJobs(0)
    setTotalJobsState(totalJobs)
    try {
      const engine = await loadEngine()
      for (let sourceIndex = 0; sourceIndex < sources.length; sourceIndex++) {
        if (cancelRequested.current) break
        const source = sources[sourceIndex]
        const inputName = `input_${sourceIndex}.${(source.file.name.split('.').pop() || 'mp4').replace(/[^a-z0-9]/gi, '')}`
        try {
          setStage(`Memuat ${source.file.name} ke mesin video…`, Math.max(2, Math.ceil(source.file.size / (30 * 1024 * 1024))))
          const inputBytes = new Uint8Array(await source.file.arrayBuffer())
          await engine.writeFile(inputName, inputBytes)
          // Release the JavaScript-side copy as soon as FFmpeg has received the file.
          inputBytes.fill(0)
          const sourceCues = includeSubtitles ? await transcribeSource(source, engine, inputName, message => setStage('Subtitle AI · ' + message, Math.max(15, Math.ceil(source.duration * 1.5)))) : []
          if (cancelRequested.current) break
          const count = mode === 'duration' ? Math.ceil(source.duration / Math.max(1, splitSeconds)) : Math.max(1, Math.min(500, splitCount))
          const length = mode === 'duration' ? Math.max(1, splitSeconds) : source.duration / count
          for (let part = 0; part < count; part++) {
            if (cancelRequested.current) break
            const start = part * length
            const duration = Math.min(length, source.duration - start)
            if (duration <= 0) continue
            const outputName = `${safeName(source.file.name)}_Part_${String(part + 1).padStart(2, '0')}.mp4`
            setStatus(`Video ${sourceIndex + 1}/${sources.length} · Membuat Part ${part + 1}/${count}`)
            progressContext.current = { completed, total: Math.max(1, totalJobs) }
            setProgress(Math.round((completed / Math.max(1, totalJobs)) * 100))
            const fastArgs = [
              '-ss', start.toFixed(3), '-i', inputName, '-t', duration.toFixed(3),
              '-map', '0:v:0', '-map', '0:a?', '-sn', '-dn',
              '-c', 'copy', '-avoid_negative_ts', 'make_zero', '-reset_timestamps', '1',
              '-movflags', '+faststart', outputName,
            ]
            const preciseArgs = [
              '-ss', start.toFixed(3), '-i', inputName, '-t', duration.toFixed(3),
              '-map', '0:v:0', '-map', '0:a?', ...(qualityHeight ? ['-vf', `scale=w='trunc(iw*min(1,${qualityHeight}/ih)/2)*2':h='trunc(ih*min(1,${qualityHeight}/ih)/2)*2'`] : []), '-c:v', 'libx264', '-preset', 'ultrafast',
              '-crf', qualityCrf, '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
              '-avoid_negative_ts', 'make_zero', outputName,
            ]
            const subtitlesBurned = includeSubtitles && sourceCues.length
              ? (setStatus(`Menempelkan subtitle ke video · Part ${part + 1}/${count}`), await burnSubtitles(engine, inputName, outputName, source, start, duration, sourceCues))
              : false
            if (!subtitlesBurned) {
              let exitCode: number
              if (!needsEncoding) {
                setStage(`⚡ Memotong tanpa render ulang · Part ${part + 1}/${count}`, Math.max(2, Math.ceil(duration * 0.08)))
                exitCode = await engine.exec(fastArgs)
                if (exitCode !== 0) {
                  setStage('Format sumber tidak mendukung pemotongan cepat. Beralih ke render kompatibel…', Math.max(8, Math.ceil(duration * 1.2)))
                  exitCode = await engine.exec(preciseArgs)
                }
              } else {
                setStage(`${exportQuality !== 'original' ? `Merender kualitas ${exportQuality}p` : 'Merender ulang untuk potongan lebih presisi'} · Part ${part + 1}/${count}`, Math.max(8, Math.ceil(duration * 1.2)))
                exitCode = await engine.exec(preciseArgs)
              }
              if (exitCode !== 0) throw new Error(`FFmpeg gagal membuat ${outputName}. Coba mode Super cepat atau gunakan video MP4 H.264.`)
            }
            const data = await engine.readFile(outputName)
            const blob = new Blob([data as Uint8Array<ArrayBuffer>], { type: 'video/mp4' })
            const outputUrl = URL.createObjectURL(blob)
        outputUrls.current.add(outputUrl)
        created.push({ id: crypto.randomUUID(), name: outputName, url: outputUrl, size: blob.size, source: source.file.name, part: part + 1, total: count, kind: 'video' })
            setOutputs([...created])
            setSelectedOutputIds(old => [...old, created[created.length - 1].id])
            await engine.deleteFile(outputName)
            completed++
            progressContext.current = { completed, total: Math.max(1, totalJobs) }
            setCompletedJobs(completed)
            setProgress(Math.round((completed / Math.max(1, totalJobs)) * 100))
          }
  
        } finally {
          await engine.deleteFile(inputName).catch(() => {})
        }
      }
      if (cancelRequested.current) {
        setStage(`Pemrosesan dihentikan. ${created.length} klip yang sudah selesai tetap tersedia.`, null)
      } else {
        setProgress(100)
        setStage(`Selesai! ${created.length} klip berhasil dibuat.`, null)
      }
    } catch (err) {
      if (cancelRequested.current) {
        setStage(`Pemrosesan dihentikan. ${created.length} klip yang sudah selesai tetap tersedia.`, null)
      } else {
        const message = err instanceof Error ? err.message : 'Terjadi kesalahan saat memproses video.'
        setError(message)
        setStage('Pemrosesan berhenti. Hasil yang sudah selesai tetap tersedia di bawah.', null)
      }
    } finally {
      setBusy(false); setEtaSeconds(null); etaDeadline.current = null
      if (processStartedAt.current !== null) setElapsedSeconds(Math.floor((Date.now() - processStartedAt.current) / 1000))
      processStartedAt.current = null
    }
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
    <section className="workspace standalone-caption">
      <div className="section-heading"><div><span className="step">AI</span><h2>Auto Caption</h2></div><span className="muted">Mode mandiri · Multi-video</span></div>
      <p className="hint">Pilih satu atau beberapa video. Caption dibuat satu per satu tanpa menjalankan Auto Split.</p>
      <button className="dropzone" type="button" onClick={() => captionPicker.current?.click()} disabled={captionBusy || busy}><span className="upload-icon">CC</span><strong>{captionFiles.length ? captionFiles.length + " video dipilih" : "Pilih video untuk Auto Caption"}</strong><span>MP4, MOV, WebM · Transkripsi Bahasa Indonesia</span><span className="browse-btn">Pilih video</span></button>
      <input ref={captionPicker} hidden type="file" accept="video/*" multiple onChange={event => { const files=Array.from(event.target.files || []); setCaptionFiles(files); setCaptionResults([]); setCaptionError(""); setCaptionStatus(files.length + " video siap diproses berurutan."); event.currentTarget.value="" }} />
      <div className="settings-card subtitle-design">
        <label>Desain caption</label>
        <div className="mode-switch">{(["classic","clean","bold","box"] as const).map(value => <button key={value} className={subtitleTemplate===value?"active":""} onClick={()=>setSubtitleTemplate(value)} disabled={captionBusy}>{value==="classic"?"Classic":value==="clean"?"Clean":value==="bold"?"Bold":"Box"}</button>)}</div>
        <div className="subtitle-controls">
          <label>Font<select value={subtitleFont} onChange={event=>setSubtitleFont(event.target.value as typeof subtitleFont)} disabled={captionBusy}><option value="sans">Sans-serif</option><option value="serif">Serif</option><option value="mono">Monospace</option><option value="rounded">Rounded</option></select></label>
          <label>Ukuran <b>{subtitleSize}px</b><input type="range" min="24" max="72" step="2" value={subtitleSize} onChange={event=>setSubtitleSize(Number(event.target.value))} disabled={captionBusy}/></label>
          <label>Animasi<select value={subtitleAnimation} onChange={event=>setSubtitleAnimation(event.target.value as typeof subtitleAnimation)} disabled={captionBusy}><option value="none">Tanpa animasi</option><option value="fade">Fade In / Out</option><option value="pop">Pop</option></select></label>
          <label>Posisi<select value={subtitlePosition} onChange={event=>setSubtitlePosition(event.target.value as typeof subtitlePosition)} disabled={captionBusy}><option value="top">Atas</option><option value="middle">Tengah</option><option value="bottom">Bawah</option></select></label>
        </div>
      </div>
      <div className="process-actions"><button className="primary-btn" type="button" onClick={generateStandaloneCaption} disabled={!captionFiles.length || captionBusy || busy}>{captionBusy ? <><span className="spinner"/> Membuat caption…</> : "✦ Buat Auto Caption"}</button>{captionResults.length>0 && <button className="zip-btn" type="button" onClick={downloadStandaloneSrt}>↓ Unduh semua SRT</button>}</div>
      <p className="status-message">{captionStatus}</p>{captionError && <div className="error-box">{captionError}</div>}
      {captionResults.length>0 && <div className="caption-results"><div className="section-heading"><div><h3>Hasil caption</h3></div><span className="muted">{captionResults.length} video</span></div>{captionResults.map(({file,cues})=><div key={file.name}><b>{file.name}</b>{cues.map((cue,index)=><div className="caption-cue" key={index}><span>{srtTimestamp(cue.start).slice(0,8)} – {srtTimestamp(cue.end).slice(0,8)}</span><p>{cue.text}</p></div>)}</div>)}</div>}
    </section>
    <section className="workspace">
      <div className="section-heading"><div><span className="step">01</span><h2>Video sumber</h2></div><span className="muted">{sources.length} video dipilih</span></div>
      <button className="dropzone" onClick={() => picker.current?.click()} disabled={busy || captionBusy}>
        <span className="upload-icon">↑</span><strong>Pilih video dari perangkat</strong><span>MP4, MOV, WebM · Bisa pilih beberapa file</span>
        <span className="browse-btn">Buka galeri</span>
      </button>
      <input ref={picker} hidden type="file" accept="video/*" multiple onChange={event => addFiles(event.target.files)} />
      {sources.length > 0 && <div className="source-list">{sources.map((source, index) => <div className="source-row" key={source.id}><span className="file-icon">▣</span><div className="file-info"><strong>{source.file.name}</strong><small>{timecode(source.duration)} · {(source.file.size / 1024 / 1024).toFixed(1)} MB</small></div><span className="file-index">{String(index + 1).padStart(2, '0')}</span><button className="remove" onClick={() => { subtitleCache.delete(source.id); setSources(old => old.filter(item => item.id !== source.id)) }} disabled={busy} aria-label="Hapus video">×</button></div>)}
      <div className="totals"><span>Total durasi <b>{timecode(totalDuration)}</b></span><span>Ukuran <b>{(totalSize / 1024 / 1024).toFixed(1)} MB</b></span></div></div>}
    </section>
    <section className="workspace">
      <div className="section-heading"><div><span className="step">02</span><h2>Atur Auto Split</h2></div><span className="muted">Klip berurutan</span></div>
      <div className="mode-switch"><button className={mode === 'duration' ? 'active' : ''} onClick={() => setMode('duration')}>Per durasi</button><button className={mode === 'count' ? 'active' : ''} onClick={() => setMode('count')}>Jumlah klip</button></div>
      {mode === 'duration' ? <div className="settings-card"><label>Durasi setiap klip</label><div className="duration-options">{[15,30,60,90,120].map(value => <button key={value} className={splitSeconds === value ? 'chosen' : ''} onClick={() => setSplitSeconds(value)}>{value}<small>detik</small></button>)}</div><div className="custom-field"><span>Atau isi durasi sendiri (detik)</span><input type="number" min="1" max="3600" value={splitSeconds} onChange={event => setSplitSeconds(Math.max(1, Math.min(3600, Number(event.target.value) || 1)))}/></div></div> : <div className="settings-card"><label>Jumlah klip per video</label><div className="count-control"><button onClick={() => setSplitCount(Math.max(1, splitCount - 1))}>−</button><strong>{splitCount}</strong><button onClick={() => setSplitCount(Math.min(500, splitCount + 1))}>+</button></div><small className="hint">Durasi dibagi rata. Maksimal 500 klip per video.</small></div>}
      <div className="output-note"><span>✦</span><p>Nama file dibuat otomatis: <b>NamaVideo_Part_01.mp4</b>, Part 02, dan seterusnya. Klip terakhir menyesuaikan sisa durasi.</p></div>
      <div className="settings-card render-settings">
        <label>Kualitas video saat ekspor</label>
        <div className="mode-switch quality-options">
          {([{value:'original',label:'Original'},{value:'480',label:'480p'},{value:'720',label:'720p HD'},{value:'1080',label:'1080p Full HD'}] as const).map(option => <button key={option.value} className={exportQuality === option.value ? 'active' : ''} onClick={() => setExportQuality(option.value)} disabled={busy}>{option.label}</button>)}
        </div>
        <small className="hint">{exportQuality === 'original' ? 'Resolusi dan kualitas mengikuti video sumber.' : `Ekspor maksimal ${exportQuality}p. Video yang lebih kecil tidak diperbesar. Proses encode ulang lebih lama.`}</small>
        <label style={{display:'block',marginTop:16}}>Kecepatan pemrosesan</label>
        <div className="mode-switch">
          <button className={renderMode === 'fast' ? 'active' : ''} onClick={() => setRenderMode('fast')} disabled={busy}>⚡ Super cepat</button>
          <button className={renderMode === 'precise' ? 'active' : ''} onClick={() => setRenderMode('precise')} disabled={busy}>Presisi</button>
        </div>
        <small className="hint">{needsEncoding ? 'Encode ulang aktif karena kualitas ekspor perlu disesuaikan atau subtitle ditempel.' : renderMode === 'fast' ? 'Tanpa encode ulang — jauh lebih cepat dan kualitas asli terjaga. Batas potong mengikuti keyframe terdekat.' : 'Encode ulang agar titik potong lebih presisi. Lebih lambat dan lebih berat untuk HP.'}</small>
      </div>
      <div className="process-actions">
        <button className="primary-btn" onClick={runSplit} disabled={!sources.length || busy || captionBusy}>{busy ? <><span className="spinner"/> Memproses…</> : <>▶ &nbsp; Mulai Auto Split</>}</button>
        {busy && <button className="cancel-btn" onClick={() => { cancelRequested.current = true; setStatus('Permintaan berhenti diterima. Menyelesaikan klip yang sedang diproses…') }}>Hentikan</button>}
      </div>
      <label className="subtitle-toggle"><input type="checkbox" checked={includeSubtitles} onChange={event => setIncludeSubtitles(event.target.checked)} disabled={busy}/> <span><b>Tempelkan subtitle otomatis ke video</b><small>Subtitle akan menyatu permanen dengan gambar video hasil split.</small></span></label>
      {includeSubtitles && <div className="settings-card subtitle-design">
        <label>Desain subtitle video</label>
        <div className="subtitle-preview-wrap">
          <div className="preview-format-control">
            <span>Format preview</span>
            <div className="mode-switch">
              <button type="button" className={subtitlePreviewFormat === 'landscape' ? 'active' : ''} onClick={() => setSubtitlePreviewFormat('landscape')} disabled={busy}>▰ Landscape 16:9</button>
              <button type="button" className={subtitlePreviewFormat === 'portrait' ? 'active' : ''} onClick={() => setSubtitlePreviewFormat('portrait')} disabled={busy}>▯ Portrait 9:16</button>
            </div>
          </div>
          <div className={`subtitle-preview-frame ${subtitlePreviewFormat} position-${subtitlePosition}`}>
            <div className={`subtitle-preview-caption template-${subtitleTemplate} font-${subtitleFont} animation-${subtitleAnimation}`} style={{ fontSize: `clamp(11px, ${subtitleSize * 0.55}px, 40px)` }}>{subtitlePreviewText || 'Tulis contoh teks subtitle…'}</div>
            <span className="preview-watermark">PREVIEW</span>
          </div>
          <label className="preview-text-label">Contoh teks subtitle
            <input className="preview-text-input" value={subtitlePreviewText} onChange={event => setSubtitlePreviewText(event.target.value)} maxLength={120} placeholder="Ketik contoh subtitle…" disabled={busy}/>
          </label>
          <small className="hint">Pratinjau berubah langsung mengikuti template, font, ukuran, animasi, dan posisi yang dipilih. Ini simulasi tampilan; hasil akhir dirender ke video.</small>
        </div>
        <small className="hint">Template</small>
        <div className="mode-switch">
          {(['classic','clean','bold','box'] as const).map(value => <button key={value} className={subtitleTemplate === value ? 'active' : ''} onClick={() => setSubtitleTemplate(value)} disabled={busy}>{value === 'classic' ? 'Classic' : value === 'clean' ? 'Clean' : value === 'bold' ? 'Bold' : 'Box'}</button>)}
        </div>
        <div className="subtitle-controls">
          <label>Font<select value={subtitleFont} onChange={event => setSubtitleFont(event.target.value as typeof subtitleFont)} disabled={busy}><option value="sans">Sans-serif</option><option value="serif">Serif</option><option value="mono">Monospace</option><option value="rounded">Rounded</option></select></label>
          <label>Ukuran <b>{subtitleSize}px</b><input type="range" min="24" max="72" step="2" value={subtitleSize} onChange={event => setSubtitleSize(Number(event.target.value))} disabled={busy}/></label>
          <label>Animasi<select value={subtitleAnimation} onChange={event => setSubtitleAnimation(event.target.value as typeof subtitleAnimation)} disabled={busy}><option value="none">Tanpa animasi</option><option value="fade">Fade In / Out</option><option value="pop">Pop</option></select></label>
          <label>Posisi<select value={subtitlePosition} onChange={event => setSubtitlePosition(event.target.value as typeof subtitlePosition)} disabled={busy}><option value="top">Atas</option><option value="middle">Tengah</option><option value="bottom">Bawah</option></select></label>
        </div>
        <small className="hint">Saat subtitle aktif, aplikasi harus merender ulang video agar teks tertanam. Proses lebih lama daripada Super cepat.</small>
      </div>}
      <div className="engine-status"><span className={ready ? 'status-dot ready' : 'status-dot'} />{ready ? 'Mesin video siap di perangkat' : 'Mesin video akan dimuat saat pertama digunakan'}</div>
      <div className="codec-check">
        <b>Kompatibilitas WebCodecs</b>
        <span className={`codec-state codec-${webCodecsStatus}`}>{webCodecsStatus === 'checking' ? 'Memeriksa dukungan H.264…' : webCodecsStatus === 'supported' ? 'Encoder H.264 tersedia di browser' : webCodecsStatus === 'unsupported' ? 'Encoder H.264 WebCodecs tidak tersedia' : 'Pemeriksaan encoder gagal di browser ini'}</span>
        <small>{webCodecsStatus === 'supported' ? 'Browser melaporkan konfigurasi H.264 720p dapat digunakan. Ini belum membuktikan akselerasi hardware aktif; ekspor tetap memakai FFmpeg sampai jalur muxing MP4 WebCodecs selesai dibuat.' : 'FFmpeg.wasm tetap menjadi mesin ekspor utama agar pemrosesan tetap kompatibel.'}</small>
      </div>
      <div className={`device-advice device-${deviceProfile.tier}`}><b>{deviceProfile.label}</b><span>{deviceProfile.memory !== null ? `RAM browser: sekitar ${deviceProfile.memory} GB` : 'RAM: tidak dilaporkan browser'} · {deviceProfile.cores !== null ? `${deviceProfile.cores} core CPU terdeteksi` : 'Jumlah core CPU tidak dilaporkan'}</span><small>{deviceProfile.tier === 'hemat' ? 'Batas file sekitar 350 MB. Proses satu video, gunakan Original tanpa subtitle, dan tutup tab lain.' : deviceProfile.tier === 'tinggi' ? 'Batas file sekitar 800 MB. Video besar tetap memerlukan RAM tambahan saat render dan ekspor.' : 'Batas file sekitar 650 MB. Proses video satu per satu dan gunakan Original tanpa subtitle untuk mengurangi beban memori.'} Setelah file dimuat ke FFmpeg, salinan sementara di JavaScript dilepas untuk mengurangi penggunaan RAM.</small></div>
      {(busy || progress > 0) && <div className="progress-wrap"><div className="progress-label"><span>{status}{busy ? ` · Klip ${completedJobs}/${totalJobsState} selesai · Berjalan ${formatElapsed(elapsedSeconds)}${etaSeconds !== null ? ` · Estimasi tahap ini ${formatEta(etaSeconds)}` : ' · Menghitung estimasi tahap…'}` : elapsedSeconds > 0 ? ` · ${completedJobs}/${totalJobsState} klip · Waktu proses ${formatElapsed(elapsedSeconds)}` : ''}</span><b>{progress}%</b></div><div className="progress-track"><div style={{width: progress + '%'}}/></div></div>}
      {error && <div className="error-box">{error}</div>}
      {!error && <p className="status-message">{status}</p>}
    </section>
    {outputs.length > 0 && <section className="workspace results">
      <div className="section-heading"><div><span className="step">03</span><h2>Hasil split</h2></div><span className="result-count">{outputs.length} klip · {(outputs.reduce((sum, item) => sum + item.size, 0) / 1024 / 1024).toFixed(1)} MB</span></div>
      <div className="download-toolbar">
        {zipBusy && <div className="zip-progress"><div className="zip-progress-label"><span>Membuat arsip ZIP · {(zipProgressBytes / 1024 / 1024).toFixed(1)} / {(zipTotalBytes / 1024 / 1024).toFixed(1)} MB</span><b>{zipProgress}%</b></div><div className="progress-track"><div style={{width: zipProgress + '%'}}/></div><small>Menyiapkan file langsung di perangkat. Jangan tutup halaman sampai unduhan dimulai.</small></div>}
        <label className="select-all"><input type="checkbox" checked={outputs.length > 0 && selectedOutputIds.length === outputs.length} onChange={event => setSelectedOutputIds(event.target.checked ? outputs.map(item => item.id) : [])}/> Pilih semua ({selectedOutputIds.length}/{outputs.length})</label>
        <div className="zip-actions">
          <button type="button" className="zip-btn secondary" onClick={() => downloadZip(outputs.filter(item => selectedOutputIds.includes(item.id)), 'Terpilih')} disabled={!selectedOutputIds.length || zipBusy}>{zipBusy ? 'Menyiapkan ZIP…' : '↓ ZIP terpilih (' + selectedOutputIds.length + ')'}</button>
          <button type="button" className="zip-btn" onClick={() => downloadZip(outputs, 'Semua')} disabled={zipBusy}>{zipBusy ? 'Menyiapkan ZIP…' : '↓ Unduh semua ZIP'}</button>
        </div>
        <button type="button" className="delete-selected-btn" onClick={() => removeOutputs(selectedOutputIds)} disabled={!selectedOutputIds.length || zipBusy}>Hapus klip terpilih ({selectedOutputIds.length})</button>
      </div>
      {outputs.map(output => <div className="result-row" key={output.id}><label className="result-select" aria-label={'Pilih ' + output.name}><input type="checkbox" checked={selectedOutputIds.includes(output.id)} onChange={event => setSelectedOutputIds(old => event.target.checked ? [...old, output.id] : old.filter(id => id !== output.id))}/></label><button type="button" className="result-play" onClick={() => setPreviewOutput(output)} aria-label={'Pratinjau ' + output.name}>▶</button><div className="file-info"><strong>{output.name}</strong><small>{output.kind === 'subtitle' ? 'File subtitle SRT · ' : 'Video MP4 · '}{output.source} · Part {output.part}/{output.total} · {(output.size / 1024 / 1024).toFixed(1)} MB</small></div><div className="result-actions"><a className="download-btn" href={output.url} download={output.name} aria-label={'Unduh ' + output.name}>↓</a><button type="button" className="delete-output-btn" onClick={() => removeOutputs([output.id])} disabled={zipBusy} aria-label={'Hapus ' + output.name} title="Hapus klip">×</button></div></div>)}
      {zipError && <div className="error-box">{zipError}</div>}
      <p className="hint">ZIP dibuat langsung di perangkat tanpa mengunggah video. File di dalam ZIP dikelompokkan berdasarkan nama video sumber. Unduh satu per satu tetap tersedia.</p>
    </section>}
    {previewOutput && <div className="preview-modal" role="dialog" aria-modal="true" aria-label="Pratinjau video" onMouseDown={event => { if (event.target === event.currentTarget) setPreviewOutput(null) }}><div className="preview-dialog"><div className="preview-dialog-head"><div><b>Pratinjau klip</b><small>{previewOutput.name}</small></div><button type="button" className="preview-close" onClick={() => setPreviewOutput(null)} aria-label="Tutup pratinjau">×</button></div><video key={previewOutput.id} className="output-video" src={previewOutput.url} controls playsInline preload="metadata">Browser Anda tidak mendukung pemutar video.</video><div className="preview-dialog-foot"><span>{(previewOutput.size / 1024 / 1024).toFixed(1)} MB · MP4</span><a className="download-btn" href={previewOutput.url} download={previewOutput.name}>↓ Unduh klip</a></div></div></div>}
    <section className="features">
      <div><span>01</span><strong>Split berurutan</strong><small>Durasi custom atau jumlah klip.</small></div>
      <div><span>02</span><strong>Batch video</strong><small>Antrean diproses satu per satu.</small></div>
      <div><span>03</span><strong>Privasi lokal</strong><small>File tidak dikirim ke server.</small></div>
    </section>
    <footer><span>AutoSplit AI <b>v0.1.0</b></span><span>Made for creators · On-device processing</span></footer>
  </main>
}