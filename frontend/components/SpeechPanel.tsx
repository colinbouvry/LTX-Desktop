import { useCallback, useEffect, useId, useRef, useState } from 'react'
import { AudioLines, Download, Loader2 } from 'lucide-react'
import { ApiClient, type ApiSuccessOf } from '../lib/api-client'
import { formatBytes } from '../lib/format'
import { logger } from '../lib/logger'
import { Select } from './ui/select'
import { Textarea } from './ui/textarea'

type SpeechVoicesResponse = ApiSuccessOf<'getSpeechVoices'>
type SpeechVoice = SpeechVoicesResponse['voices'][number]
type SpeechEngine = SpeechVoicesResponse['engines'][number]
type EngineId = SpeechEngine['id']
type DownloadProgress = ApiSuccessOf<'getModelDownloadProgress'>

// Backend ships espeak-ng style codes; the wording lives here so it can iterate without
// a backend deploy.
const LANGUAGE_LABELS: Record<string, string> = {
  'en-us': 'English (US)',
  'en-gb': 'English (UK)',
  'fr-fr': 'French',
  es: 'Spanish',
  it: 'Italian',
  'pt-br': 'Portuguese (BR)',
  hi: 'Hindi',
  ja: 'Japanese',
  cmn: 'Chinese',
}

const SPEED_OPTIONS = [0.8, 0.9, 1.0, 1.1, 1.2] as const
const TEXT_MAX_CHARS = 5000

// Kokoro voice ids are `<lang><gender>_<name>` (e.g. "af_heart"): the gender letter is
// the only cue a user has when picking among names like Alloy, Kore or Fenrir. Pocket
// voices are plain first names and are shown as such.
function voiceLabel(voice: SpeechVoice): string {
  if (voice.engine !== 'kokoro') {
    return voice.id.charAt(0).toUpperCase() + voice.id.slice(1).replace(/_/g, ' ')
  }
  const [prefix = '', rawName = voice.id] = voice.id.split('_', 2)
  const name = rawName.charAt(0).toUpperCase() + rawName.slice(1)
  const gender = prefix.charAt(1) === 'f' ? 'female' : prefix.charAt(1) === 'm' ? 'male' : null
  return gender ? `${name} (${gender})` : name
}

function groupByLanguage(voices: readonly SpeechVoice[]): Array<[string, SpeechVoice[]]> {
  const groups = new Map<string, SpeechVoice[]>()
  for (const voice of voices) {
    const list = groups.get(voice.language) ?? []
    list.push(voice)
    groups.set(voice.language, list)
  }
  return [...groups.entries()]
}

type CatalogState =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'ready'; voices: SpeechVoice[]; engines: SpeechEngine[]; defaultEngine: EngineId }
  | { kind: 'failed'; message: string }

// Microphone-style button next to the A2V audio drop zone → popover that synthesizes a
// voiceover line locally on the CPU (Pocket TTS by default, Kokoro as the lighter
// engine) and hands the resulting wav path back to be attached exactly as a dropped
// file would be. Same native-popover mechanics as LoraInfoPopover: top layer, ESC +
// click-outside dismiss.
export function SpeechPanel({ onAudioReady }: { onAudioReady: (path: string) => void }) {
  const id = useId()
  const btnRef = useRef<HTMLButtonElement>(null)
  const popRef = useRef<HTMLDivElement>(null)

  const [catalog, setCatalog] = useState<CatalogState>({ kind: 'idle' })
  const [engineId, setEngineId] = useState<EngineId | null>(null)
  const [engineSizes, setEngineSizes] = useState<Partial<Record<EngineId, number>>>({})
  const [text, setText] = useState('')
  const [voice, setVoice] = useState<string>('')
  const [speed, setSpeed] = useState<number>(1.0)
  const [isSynthesizing, setIsSynthesizing] = useState(false)
  const [synthError, setSynthError] = useState<string | null>(null)
  const [lastClip, setLastClip] = useState<{ duration: number; engine: string } | null>(null)

  const [downloadSessionId, setDownloadSessionId] = useState<string | null>(null)
  const [downloadingEngine, setDownloadingEngine] = useState<EngineId | null>(null)
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null)
  const [downloadError, setDownloadError] = useState<string | null>(null)

  const loadCatalog = useCallback(async () => {
    setCatalog({ kind: 'loading' })
    const result = await ApiClient.getSpeechVoices()
    if (!result.ok) {
      setCatalog({ kind: 'failed', message: result.error.message })
      return
    }
    const { voices, engines, default_engine: defaultEngine } = result.data
    setCatalog({ kind: 'ready', voices, engines, defaultEngine })
    // The default engine is the one to offer, installed or not: an engine that is not
    // there yet shows its download instead of quietly falling back to another one.
    setEngineId((current) => current ?? defaultEngine)

    // Real sizes from the checkpoint specs rather than numbers copied into the UI that
    // would drift the day a model file changes.
    const missing = engines.filter((e) => !e.available)
    if (missing.length > 0) {
      const described = await ApiClient.describeCheckpoints({
        cp_ids: missing.flatMap((e) => e.cp_ids),
      })
      if (described.ok) {
        const sizeById = new Map(described.data.checkpoints.map((cp) => [cp.cp_id, cp.size_bytes]))
        const sizes: Partial<Record<EngineId, number>> = {}
        for (const e of missing) {
          sizes[e.id] = e.cp_ids.reduce((sum, cp) => sum + (sizeById.get(cp) ?? 0), 0)
        }
        setEngineSizes(sizes)
      }
    }
  }, [])

  const engines = catalog.kind === 'ready' ? catalog.engines : []
  const engine = engines.find((e) => e.id === engineId) ?? null
  const engineVoices = catalog.kind === 'ready' && engineId
    ? catalog.voices.filter((v) => v.engine === engineId)
    : []

  // Keep the user's pick across reopen; otherwise start on the engine's first voice,
  // preferring a French one — the default engine's pack is French.
  useEffect(() => {
    if (engineVoices.length === 0) return
    setVoice((current) =>
      current && engineVoices.some((v) => v.id === current)
        ? current
        : engineVoices.find((v) => v.language === 'fr-fr')?.id ?? engineVoices[0]?.id ?? '',
    )
  }, [engineVoices])

  // The popover is viewport-fixed in the top layer; anchor it above the trigger on open.
  const anchor = () => {
    const btn = btnRef.current, pop = popRef.current
    if (!btn || !pop) return
    const r = btn.getBoundingClientRect()
    pop.style.margin = '0'
    pop.style.right = 'auto'
    pop.style.top = 'auto'
    pop.style.left = `${Math.max(8, r.left)}px`
    pop.style.bottom = `${window.innerHeight - r.top + 6}px`
  }

  const handleOpen = () => {
    anchor()
    // Re-check anything but a settled catalog with every engine installed: a pack may
    // have been downloaded from Settings since the panel last looked.
    const settled = catalog.kind === 'ready' && catalog.engines.every((e) => e.available)
    if (!settled && catalog.kind !== 'loading' && downloadSessionId === null) {
      void loadCatalog()
    }
  }

  const startDownload = async (target: SpeechEngine) => {
    setDownloadError(null)
    setDownloadProgress(null)
    const result = await ApiClient.startModelDownload({ type: 'download', cp_ids: target.cp_ids })
    if (!result.ok) {
      setDownloadError(result.error.message)
      return
    }
    if (result.data.status === 'started') {
      setDownloadingEngine(target.id)
      setDownloadSessionId(result.data.sessionId)
      return
    }
    setDownloadError('Unexpected response while starting the download.')
  }

  useEffect(() => {
    if (!downloadSessionId) return
    const poll = async () => {
      const result = await ApiClient.getModelDownloadProgress({ sessionId: downloadSessionId })
      if (!result.ok) {
        logger.error(`Speech model download poll error: ${result.error.message}`)
        return
      }
      const progress = result.data
      setDownloadProgress(progress)
      if (progress.status === 'error') {
        setDownloadSessionId(null)
        setDownloadingEngine(null)
        setDownloadError(progress.error || 'Download failed.')
      } else if (progress.status === 'complete') {
        setDownloadSessionId(null)
        setDownloadingEngine(null)
        void loadCatalog()
      }
    }
    void poll()
    const interval = setInterval(poll, 500)
    return () => clearInterval(interval)
  }, [downloadSessionId, loadCatalog])

  const synthesize = async () => {
    const trimmed = text.trim()
    if (!trimmed || !voice || !engineId) return
    setIsSynthesizing(true)
    setSynthError(null)
    const result = await ApiClient.synthesizeSpeech({ text: trimmed, voice, speed, engine: engineId })
    setIsSynthesizing(false)
    if (!result.ok) {
      setSynthError(result.error.message)
      return
    }
    setLastClip({ duration: result.data.duration, engine: engine?.label ?? result.data.engine })
    onAudioReady(result.data.audio_path)
    // `hidePopover` is missing from @types/react 18.3's lib typings; guard rather than cast blind.
    const pop = popRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null
    pop?.hidePopover?.()
  }

  // Native Popover API attrs missing from @types/react 18.3's JSX; cast so they render.
  const popoverAttrs = { popover: 'auto' } as unknown as React.HTMLAttributes<HTMLDivElement>
  const triggerAttrs = { popovertarget: id } as unknown as React.ButtonHTMLAttributes<HTMLButtonElement>

  const downloadPercent =
    downloadProgress?.status === 'downloading' ? Math.round(downloadProgress.total_progress) : 0
  const engineSize = engine ? engineSizes[engine.id] : undefined

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        {...triggerAttrs}
        onClick={handleOpen}
        aria-label="Generate speech"
        title="Generate speech for A2V"
        className="relative w-10 h-10 mt-2 self-start rounded-lg border-2 border-dashed border-zinc-700 hover:border-zinc-500 transition-colors flex items-center justify-center flex-shrink-0"
      >
        <AudioLines className="h-4 w-4 text-zinc-500" />
      </button>

      <div
        ref={popRef}
        id={id}
        {...popoverAttrs}
        aria-label="Generate speech"
        className="w-80 rounded-lg border border-zinc-700 bg-zinc-900 p-3 text-left text-white shadow-xl"
      >
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="text-xs font-semibold text-white">Generate speech</div>
          {engines.length > 1 && (
            <Select
              value={engineId ?? ''}
              onChange={(e) => setEngineId(e.target.value as EngineId)}
              className="h-7 w-40 py-0 text-xs"
              aria-label="Speech engine"
            >
              {engines.map((e) => (
                <option key={e.id} value={e.id}>{e.label}{e.available ? '' : ' (download)'}</option>
              ))}
            </Select>
          )}
        </div>

        {catalog.kind === 'loading' && (
          <div className="flex items-center gap-2 text-xs text-zinc-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" /> Loading voices…
          </div>
        )}

        {catalog.kind === 'failed' && (
          <div className="text-xs text-red-400">{catalog.message}</div>
        )}

        {catalog.kind === 'ready' && engine && !engine.available && (
          <div className="flex flex-col gap-2">
            <p className="text-xs text-zinc-400">
              {engine.label} runs locally on the CPU. Download its voices once
              {engineSize !== undefined ? ` (${formatBytes(engineSize)})` : ''}.
            </p>
            {downloadingEngine === engine.id ? (
              <div className="flex flex-col gap-1">
                <div className="h-1.5 w-full overflow-hidden rounded bg-zinc-800">
                  <div className="h-full bg-emerald-500 transition-[width]" style={{ width: `${downloadPercent}%` }} />
                </div>
                <div className="text-[11px] text-zinc-500">Downloading… {downloadPercent}%</div>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => { void startDownload(engine) }}
                disabled={downloadSessionId !== null}
                className="inline-flex items-center justify-center gap-2 rounded-md bg-zinc-800 px-3 py-1.5 text-sm text-zinc-300 transition-colors hover:bg-zinc-700 hover:text-white disabled:cursor-default disabled:text-zinc-500"
              >
                <Download className="h-4 w-4" /> Download {engine.label}
              </button>
            )}
            {downloadError && <div className="text-xs text-red-400">{downloadError}</div>}
          </div>
        )}

        {catalog.kind === 'ready' && engine && engine.available && (
          <div className="flex flex-col gap-2">
            <Textarea
              value={text}
              onChange={(e) => setText(e.target.value.slice(0, TEXT_MAX_CHARS))}
              placeholder="What should be said…"
              className="min-h-[72px] py-2"
              charCount={text.length}
              maxChars={TEXT_MAX_CHARS}
            />
            <div className={engine.supports_speed ? 'grid grid-cols-[1fr_auto] gap-2' : 'grid grid-cols-1'}>
              <Select value={voice} onChange={(e) => setVoice(e.target.value)} className="h-9" aria-label="Voice">
                {groupByLanguage(engineVoices).map(([language, voices]) => (
                  <optgroup key={language} label={LANGUAGE_LABELS[language] ?? language}>
                    {voices.map((v) => (
                      <option key={v.id} value={v.id}>{voiceLabel(v)}</option>
                    ))}
                  </optgroup>
                ))}
              </Select>
              {engine.supports_speed && (
                <Select value={String(speed)} onChange={(e) => setSpeed(Number(e.target.value))} className="h-9 w-24" aria-label="Speed">
                  {SPEED_OPTIONS.map((s) => (
                    <option key={s} value={String(s)}>{s.toFixed(1)}×</option>
                  ))}
                </Select>
              )}
            </div>
            <button
              type="button"
              onClick={() => { void synthesize() }}
              disabled={isSynthesizing || !text.trim() || !voice}
              className="inline-flex items-center justify-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-sm text-white transition-colors hover:bg-emerald-500 disabled:cursor-default disabled:bg-zinc-800 disabled:text-zinc-500"
            >
              {isSynthesizing ? <Loader2 className="h-4 w-4 animate-spin" /> : <AudioLines className="h-4 w-4" />}
              {isSynthesizing ? 'Generating…' : 'Generate & attach'}
            </button>
            {synthError && <div className="text-xs text-red-400">{synthError}</div>}
            {lastClip && !synthError && (
              <div className="text-[11px] text-zinc-500">
                Last clip: {lastClip.duration.toFixed(1)}s ({lastClip.engine}), attached as A2V audio.
              </div>
            )}
          </div>
        )}
      </div>
    </>
  )
}
