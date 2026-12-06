import { useEffect, useRef, useState } from 'react'
import './App.css'
import { colorizeImage, fetchModels } from './api'
import { CropWorkspace } from './components/CropWorkspace'
import { ModelSelection } from './components/ModelSelection'
import { Results } from './components/Results'
import type { ColorizeResponse, ModelMetadata } from './types'

function App() {
  const abortRef = useRef<AbortController | null>(null)
  const [models, setModels] = useState<ModelMetadata[]>([])
  const [modelsLoading, setModelsLoading] = useState(true)
  const [modelsError, setModelsError] = useState('')
  const [selectedId, setSelectedId] = useState('')
  const [workspaceKey, setWorkspaceKey] = useState(0)
  const [croppedBlob, setCroppedBlob] = useState<Blob | null>(null)
  const [croppedUrl, setCroppedUrl] = useState('')
  const [processing, setProcessing] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<ColorizeResponse | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    fetchModels(controller.signal)
      .then((payload) => {
        setModels(payload.models)
        const availableModels = payload.models.filter((model) => model.status !== 'unavailable')
        const defaultModel =
          availableModels.find((model) => model.id === payload.default_model) ||
          availableModels.find((model) => model.default) ||
          availableModels[0]
        setSelectedId(defaultModel?.id || '')
      })
      .catch((fetchError) => {
        if (!controller.signal.aborted) {
          setModelsError(fetchError instanceof Error ? fetchError.message : 'Models could not be loaded.')
        }
      })
      .finally(() => setModelsLoading(false))
    return () => controller.abort()
  }, [])

  function handleCropReady(blob: Blob) {
    if (croppedUrl) URL.revokeObjectURL(croppedUrl)
    setCroppedBlob(blob)
    setCroppedUrl(URL.createObjectURL(blob))
    setResult(null)
    setError('')
  }

  function clearCropResult() {
    if (croppedUrl) URL.revokeObjectURL(croppedUrl)
    setCroppedBlob(null)
    setCroppedUrl('')
    setResult(null)
    setError('')
  }

  function resetWorkspace() {
    abortRef.current?.abort()
    clearCropResult()
    setProcessing(false)
    setWorkspaceKey((key) => key + 1)
  }

  async function submit() {
    if (!croppedBlob || !selectedId || processing) return
    setProcessing(true)
    setError('')
    setResult(null)
    const controller = new AbortController()
    abortRef.current = controller
    try {
      const response = await colorizeImage(croppedBlob, selectedId, controller.signal)
      setResult(response)
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : 'An unexpected error occurred.')
    } finally {
      setProcessing(false)
      abortRef.current = null
    }
  }

  return (
    <div className="publication">
      <header className="masthead">
        <div className="masthead-meta">
          <span>VOL. 01 / ISSUE 001</span>
          <span>EST. 2026</span>
        </div>
        <h1>CHROMIFY</h1>
        <p>THE COLORIZATION JOURNAL</p>
        <nav aria-label="Primary navigation">
          <a className="active" href="#playground">Playground</a>
          <a href="#models">The models</a>
          <a href="#about">About the project</a>
        </nav>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <span className="red-label">The color experiment</span>
            <h2>Every image<br />has another<br />life.</h2>
            <p>An experimental image colorization laboratory. Bring a photograph, choose an algorithm, and rediscover its colors.</p>
          </div>
          <div className="hero-plate" aria-label="Editorial monochrome portrait study">
            <div className="portrait-placeholder">
              <span className="portrait-index">FIG. 01</span>
              <span className="placeholder-a" aria-hidden="true">A</span>
              <span className="placeholder-figure" aria-hidden="true" />
              <span className="portrait-caption">A study in light<br />before color.</span>
            </div>
            <p>PLATE 001 <span>／</span> THE LATENT STUDY</p>
          </div>
        </section>

        <section id="playground" className="workspace">
          <CropWorkspace
            key={workspaceKey}
            onCropReady={handleCropReady}
            onCropStart={clearCropResult}
            onReset={resetWorkspace}
            disabled={processing}
          />
          <ModelSelection
            models={models}
            selectedId={selectedId}
            loading={modelsLoading}
            error={modelsError}
            onSelect={setSelectedId}
            onSubmit={submit}
            canSubmit={Boolean(croppedBlob && selectedId)}
            processing={processing}
          />
        </section>

        {error && <p className="submission-error" role="alert">{error}</p>}
        {processing && (
          <section className="processing-state" aria-live="polite">
            <span className="processing-mark">●</span>
            <h2>Developing your image…</h2>
          </section>
        )}
        {result && (
          <Results
            croppedUrl={croppedUrl}
            result={result}
            onReset={resetWorkspace}
          />
        )}

        <section id="models" className="model-register">
          <div className="register-heading">
            <span>04</span>
            <h2>The model register</h2>
          </div>
          <div className="register-columns">
            {models.map((model) => (
              <article key={model.id}>
                <span className="model-family">{model.family}</span>
                <h3>{model.name}</h3>
                {model.experimental && <em>Experimental</em>}
                <p>{model.description}</p>
                <small>{model.status}{model.unavailable_reason ? ` — ${model.unavailable_reason}` : ''}</small>
              </article>
            ))}
          </div>
        </section>

        <section id="about" className="about">
          <div className="about-heading">
            <span className="eyebrow">05 / About the project</span>
            <h2>What is<br />CHROMIFY?</h2>
          </div>
          <div className="about-content">
            <p className="about-intro">
              CHROMIFY is an academic, experimental machine-learning project exploring
              automatic colorization of grayscale portrait photographs. Given a portrait,
              it predicts plausible missing color information and renders an interpretation.
            </p>

            <div className="about-columns">
              <article className="science-note">
                <span className="eyebrow">The science behind the color</span>
                <h3>Lightness remains.<br />Chroma is estimated.</h3>
                <p>
                  The image is represented in CIELAB. A model receives the Lightness
                  (<i>L</i>) channel and predicts the two chroma channels, <i>a</i> and <i>b</i>.
                  Those predictions are recombined with the original Lightness to form
                  the colorized image.
                </p>
                <div className="lab-key" aria-label="CIELAB channels">
                  <div><b>L</b><span>Lightness</span></div>
                  <div><b>a</b><span>Green ↔ red</span></div>
                  <div><b>b</b><span>Blue ↔ yellow</span></div>
                </div>
              </article>

              <article className="process-note">
                <span className="eyebrow">The process / in five steps</span>
                <ol>
                  <li><span>01</span><p>A photograph is uploaded.</p></li>
                  <li><span>02</span><p>It is cropped to a consistent 4:5 portrait frame.</p></li>
                  <li><span>03</span><p>The crop is converted into CIELAB color space.</p></li>
                  <li><span>04</span><p>The selected model predicts chroma from Lightness.</p></li>
                  <li><span>05</span><p>Predicted chroma is joined with Lightness to make the result.</p></li>
                </ol>
              </article>
            </div>

            <aside className="limitations-note">
              <span className="eyebrow">Limitations / read the image carefully</span>
              <p>
                A grayscale photograph does not contain enough information to determine
                its original colors with certainty. The generated colors are estimates,
                not recovered historical facts. CHROMIFY compares approaches to image
                colorization; it does not claim historically accurate reconstruction.
              </p>
            </aside>
          </div>
        </section>
      </main>

      <footer>
        <div className="footer-title">CHROMIFY PLAYGROUND</div>
        <p>An experimental study in machine learning and image colorization.</p>
        <p>Built as part of the CHROMIFY project.</p>
      </footer>
    </div>
  )
}

export default App
