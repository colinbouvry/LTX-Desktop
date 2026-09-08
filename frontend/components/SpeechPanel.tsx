import { useCallback, useEffect, useId, useRef, useState } from 'react'
import { AudioLines, Download, Loader2 } from 'lucide-react'
import { ApiClient, type ApiRequestBodyOf, type ApiSuccessOf } from '../lib/api-client'
import { formatBytes } from '../lib/format'
import { logger } from '../lib/logger'
import { Select } from './ui/select'
import { Textarea } from './ui/textarea'

type SpeechVoice = ApiSuccessOf<'getSpeechVoices'>['voices'][number]
type DownloadProgress = ApiSuccessOf<'getModelDownloadProgress'>
type StartModelDownloadBody = NonNullable<ApiRequestBodyOf<'startModelDownload'>>
type ModelCheckpointID = NonNullable<StartModelDownloadBody['cp_ids']>[number]

// Both files or nothing: the backend loader raises on a missing one rather than degrading.
const SPEECH_CP_IDS: ModelCheckpointID[] = ['kokoro-82m-onnx', 'kokoro-82m-voices']

// Backend ships espeak-ng codes derived from the voice name; the wording lives here so it
// can iterate without a backend deploy.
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
// the only cue a user has when picking among names like Alloy, Kore or Fenrir.
function voiceLabel(voice: SpeechVoice): string {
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

type VoicesState =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'missing'; sizeBytes: number | null }
  | { kind: 'ready'; voices: SpeechVoice[] }
  | { kind: 'failed'; message: string }

// Microphone-style button next to the A2V audio drop zone → popover that synthesizes a
// voiceover line locally (Kokoro on the CPU, so it never waits on the GPU slot) and hands
// the resulting wav path back to be attached exactly as a dropped file would be. Same
// native-popover mechanics as LoraInfoPopover: top layer, ESC + click-outside dismiss.
export function SpeechPanel({ onAudioReady }: { onAudioReady: (path: string) => void }) {
  const id = useId()
  const btnRef = useRef<HTMLButtonElement>(null)
  const popRef = useRef<HTMLDivElement>(null)

  const [voicesState, setVoicesState] = useState<VoicesState>({ kind: 'idle' })
  const [text, setText] = useState('')
  const [voice, setVoice] = useState<string>('')
  const [speed, setSpeed] = useState<number>(1.0)
  const [isSynthesizing, setIsSynthesizing] = useState(false)
  const [synthError, setSynthError] = useState<string | null>(null)
  const [lastDuration, setLastDuration] = useState<number | null>(null)

  const [downloadSessionId, setDownloadSessionId] = useState<string | null>(null)
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null)
  const [downloadError, setDownloadError] = useState<string | null>(null)

  const loadVoices = useCallback(async () => {
    setVoicesState({ kind: 'loading' })
    const result = await ApiClient.getSpeechVoices()
    if (!result.ok) {
      setVoicesState({ kind: 'failed', message: result.error.message })
      return
    }
    if (!result.data.available) {
      // Real size from the checkpoint specs rather than a number copied into the UI that
      // would drift the day the model file changes.
      const described = await ApiClient.describeCheckpoints({ cp_ids: SPEECH_CP_IDS })
      const sizeBytes = described.ok
        ? described.data.checkpoints.reduce((sum, cp) => sum + cp.size_bytes, 0)
        : null
      setVoicesState({ kind: 'missing', sizeBytes })
      return
    }
    const voices = result.data.voices
    setVoicesState({ kind: 'ready', voices })
    // Keep the user's pick across reopen; otherwise start on an American English female
    // voice, which is where most people begin.
    setVoice((current) =>
      current && voices.some((v) => v.id === current)
        ? current
        : voices.find((v) => v.id === 'af_heart')?.id ?? voices[0]?.id ?? '',
    )
  }, [])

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
    // Re-check anything but a settled voice list: the model may have been downloaded
    // from Settings since the panel last saw it missing.
    if (voicesState.kind !== 'ready' && voicesState.kind !== 'loading' && downloadSessionId === null) {
      void loadVoices()
    }
  }

  const startDownload = async () => {
    setDownloadError(null)
    setDownloadProgress(null)
    const result = await ApiClient.startModelDownload({ type: 'download', cp_ids: SPEECH_CP_IDS })
    if (!result.ok) {
      setDownloadError(result.error.message)
      return
    }
    if (result.data.status === 'started') {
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
        setDownloadError(progress.error || 'Download failed.')
      } else if (progress.status === 'complete') {
        setDownloadSessionId(null)
        void loadVoices()
      }
    }
    void poll()
    const interval = setInterval(poll, 500)
    return () => clearInterval(interval)
  }, [downloadSessionId, loadVoices])

  const synthesize = async () => {
    const trimmed = text.trim()
    if (!trimmed || !voice) return
    setIsSynthesizing(true)
    setSynthError(null)
    const result = await ApiClient.synthesizeSpeech({ text: trimmed, voice, speed })
    setIsSynthesizing(false)
    if (!result.ok) {
      setSynthError(result.error.message)
      return
    }
    setLastDuration(result.data.duration)
    onAudioReady(result.data.audio_path)
    // `hidePopover` is missing from @types/react 18.3's lib typings; guard rather than cast blind.
    const pop = popRef.current as (HTMLDivElement & { hidePopover?: () => void }) | null
    pop?.hidePopover?.()
  }

  // Native Popover API attrs missing from @types/react 18.3's JSX; cast so they render.
  const popoverAttrs = { popover: 'auto' } as unknown as React.HTMLAttributes<HTMLDivElement>
  const triggerAttrs = { popovertarget: id } as unknown as React.ButtonHTMLAttributes<HTMLButtonElement>

  const downloading = downloadSessionId !== null
  const downloadPercent =
    downloadProgress?.status === 'downloading' ? Math.round(downloadProgress.total_progress * 100) : 0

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
        <div className="mb-2 text-xs font-semibold text-white">Generate speech</div>

        {voicesState.kind === 'loading' && (
          <div className="flex items-center gap-2 text-xs text-zinc-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" /> Loading voices…
          </div>
        )}

        {voicesState.kind === 'failed' && (
          <div className="text-xs text-red-400">{voicesState.message}</div>
        )}

        {voicesState.kind === 'missing' && (
          <div className="flex flex-col gap-2">
            <p className="text-xs text-zinc-400">
              Speech runs locally on the CPU. Download the voice model once
              {voicesState.sizeBytes !== null ? ` (${formatBytes(voicesState.sizeBytes)})` : ''}.
            </p>
            {downloading ? (
              <div className="flex flex-col gap-1">
                <div className="h-1.5 w-full overflow-hidden rounded bg-zinc-800">
                  <div className="h-full bg-emerald-500 transition-[width]" style={{ width: `${downloadPercent}%` }} />
                </div>
                <div className="text-[11px] text-zinc-500">Downloading… {downloadPercent}%</div>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => { void startDownload() }}
                className="inline-flex items-center justify-center gap-2 rounded-md bg-zinc-800 px-3 py-1.5 text-sm text-zinc-300 transition-colors hover:bg-zinc-700 hover:text-white"
              >
                <Download className="h-4 w-4" /> Download voice model
              </button>
            )}
            {downloadError && <div className="text-xs text-red-400">{downloadError}</div>}
          </div>
        )}

        {voicesState.kind === 'ready' && (
          <div className="flex flex-col gap-2">
            <Textarea
              value={text}
              onChange={(e) => setText(e.target.value.slice(0, TEXT_MAX_CHARS))}
              placeholder="What should be said…"
              className="min-h-[72px] py-2"
              charCount={text.length}
              maxChars={TEXT_MAX_CHARS}
            />
            <div className="grid grid-cols-[1fr_auto] gap-2">
              <Select value={voice} onChange={(e) => setVoice(e.target.value)} className="h-9">
                {groupByLanguage(voicesState.voices).map(([language, voices]) => (
                  <optgroup key={language} label={LANGUAGE_LABELS[language] ?? language}>
                    {voices.map((v) => (
                      <option key={v.id} value={v.id}>{voiceLabel(v)}</option>
                    ))}
                  </optgroup>
                ))}
              </Select>
              <Select value={String(speed)} onChange={(e) => setSpeed(Number(e.target.value))} className="h-9 w-24">
                {SPEED_OPTIONS.map((s) => (
                  <option key={s} value={String(s)}>{s.toFixed(1)}×</option>
                ))}
              </Select>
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
            {lastDuration !== null && !synthError && (
              <div className="text-[11px] text-zinc-500">Last clip: {lastDuration.toFixed(1)}s, attached as A2V audio.</div>
            )}
          </div>
        )}
      </div>
    </>
  )
}
