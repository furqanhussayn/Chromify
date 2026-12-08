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
  const [compareAll, setCompareAll] = useState(false)
  const [workspaceKey, setWorkspaceKey] = useState(0)
  const [croppedBlob, setCroppedBlob] = useState<Blob | null>(null)
  const [croppedUrl, setCroppedUrl] = useState('')
  const [processing, setProcessing] = useState(false)
  const [comparisonProgress, setComparisonProgress] = useState('')
  const [error, setError] = useState('')
  const [results, setResults] = useState<ColorizeResponse[] | null>(null)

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
    setResults(null)
    setError('')
  }

  function clearCropResult() {
    if (croppedUrl) URL.revokeObjectURL(croppedUrl)
    setCroppedBlob(null)
    setCroppedUrl('')
    setResults(null)
    setError('')
  }

  function resetWorkspace() {
    abortRef.current?.abort()
    clearCropResult()
    setProcessing(false)
    setComparisonProgress('')
    setWorkspaceKey((key) => key + 1)
  }

  async function submit() {
    const availableModels = models.filter((model) => model.status !== 'unavailable')
    const selectedModels = compareAll
      ? availableModels
      : availableModels.filter((model) => model.id === selectedId)
    if (!croppedBlob || selectedModels.length === 0 || processing) return
    setProcessing(true)
    setError('')
    setResults(null)
    const controller = new AbortController()
    abortRef.current = controller
    const completed: ColorizeResponse[] = []
    const failures: string[] = []

    try {
      for (const [index, model] of selectedModels.entries()) {
        if (controller.signal.aborted) return
        setComparisonProgress(
          compareAll
            ? `Running ${index + 1} of ${selectedModels.length}: ${model.name}`
            : `Running ${model.name}…`,
        )
        try {
          completed.push(await colorizeImage(croppedBlob, model.id, controller.signal))
        } catch (requestError) {
          if (controller.signal.aborted) return
          const reason = requestError instanceof Error ? requestError.message : 'Unknown error'
          failures.push(`${model.name}: ${reason}`)
        }
      }

      if (completed.length > 0) setResults(completed)
      if (failures.length > 0) {
        setError(`Some model runs failed. ${failures.join(' ')}`)
      } else if (completed.length === 0) {
        setError('No models could complete the colorization.')
      }
    } finally {
      if (abortRef.current === controller) {
        setProcessing(false)
        setComparisonProgress('')
        abortRef.current = null
      }
    }

  }

  function handleModelSelect(id: string) {
    setCompareAll(false)
    setSelectedId(id)
  }

  function handleCompareAll() {
    setCompareAll(true)
  }

  const availableModelCount = models.filter((model) => model.status !== 'unavailable').length

  return (
    <div className="app-shell">
      <header className="site-header">
        <a className="brand" href="#top" aria-label="Chromify home">
          <span className="brand-mark" aria-hidden="true">C</span>
          <span>CHROMIFY</span>
        </a>
        <nav aria-label="Primary navigation">
          <a href="#playground">Playground</a>
          <a href="#about">About</a>
          <a href="#benchmarks">Benchmarks</a>
        </nav>
      </header>

      <main id="top">
        <section className="intro">
          <div>
            <p className="eyebrow">Portrait colorization playground</p>
            <h1>Give grayscale a little color.</h1>
            <p className="intro-copy">
              Upload a portrait, choose a model, and compare its color estimate
              with the original.
            </p>
          </div>
          <div className="workflow-note" aria-label="Three-step workflow">
            <span>01 <b>Upload</b></span>
            <span>02 <b>Crop</b></span>
            <span>03 <b>Colorize</b></span>
          </div>
        </section>

        <section id="playground" className="playground-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">Start a new image</p>
              <h2>Colorize a portrait</h2>
            </div>
            <span className="output-size">128 × 160 output</span>
          </div>

          <div className="workspace">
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
              compareAll={compareAll}
              availableModelCount={availableModelCount}
              loading={modelsLoading}
              error={modelsError}
              onSelect={handleModelSelect}
              onCompareAll={handleCompareAll}
              onSubmit={submit}
              canSubmit={Boolean(croppedBlob && (compareAll || selectedId))}
              processing={processing}
            />
          </div>

          {error && <p className="submission-error" role="alert">{error}</p>}
          {processing && (
            <div className="processing-state" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              <p>{comparisonProgress || 'Colorizing your portrait…'}</p>
            </div>
          )}
        </section>

        {results && results.length > 0 && (
          <Results
            croppedUrl={croppedUrl}
            results={results}
            onReset={resetWorkspace}
          />
        )}

        <section id="about" className="about-note">
          <div>
            <p className="eyebrow">About the result</p>
            <h2>Color is an estimate.</h2>
          </div>
          <p>
            Grayscale images do not contain enough information to recover their
            original colors with certainty. CHROMIFY produces an interpretation,
            not a historical record.
          </p>
        </section>

        <section id="benchmarks" className="benchmark-panel" aria-labelledby="benchmarks-title">
          <div className="benchmark-heading">
            <div>
              <p className="eyebrow">Model benchmarks</p>
              <h2 id="benchmarks-title">500-image validation comparison</h2>
            </div>
            <span className="benchmark-sample">Shared validation set</span>
          </div>
          <div className="benchmark-table-wrap">
            <table className="benchmark-table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">RGB MAE ↓</th>
                  <th scope="col">PSNR ↑</th>
                  <th scope="col">SSIM ↑</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Random Forest</th>
                  <td>0.0429</td>
                  <td>24.93 dB</td>
                  <td>0.9198</td>
                </tr>
                <tr>
                  <th scope="row">CNN</th>
                  <td>0.0431</td>
                  <td>24.91 dB</td>
                  <td>0.9330</td>
                </tr>
                <tr>
                  <th scope="row">U-Net</th>
                  <td>0.0379</td>
                  <td>26.04 dB</td>
                  <td>0.9434</td>
                </tr>
                <tr>
                  <th scope="row">Weighted U-Net</th>
                  <td>0.0381</td>
                  <td>26.02 dB</td>
                  <td>0.9385</td>
                </tr>
                <tr>
                  <th scope="row">MobileNetV2</th>
                  <td>0.0373</td>
                  <td>26.17 dB</td>
                  <td>0.9450</td>
                </tr>
                <tr>
                  <th scope="row">Autoencoder</th>
                  <td>0.0409</td>
                  <td>25.31 dB</td>
                  <td>0.9335</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="benchmark-note">
            Metrics are mean RGB scores on the same 500 validation portraits. Lower MAE is
            better; higher PSNR and SSIM are better. MobileNetV2 and Autoencoder checkpoint
            split fingerprints differ from this validation split, so those rows are
            diagnostic and may include training overlap.
          </p>
        </section>
      </main>

      <footer className="site-footer">
        <span>CHROMIFY</span>
        <span>Experimental portrait colorization</span>
      </footer>
    </div>
  )
}

export default App
