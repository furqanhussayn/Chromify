import { useState, type CSSProperties } from 'react'
import type { ColorizeResponse } from '../types'

interface ResultsProps {
  croppedUrl: string
  results: ColorizeResponse[]
  onReset: () => void
}

export function Results({ croppedUrl, results, onReset }: ResultsProps) {
  const [position, setPosition] = useState(50)
  const firstResult = results[0]
  if (!firstResult) return null

  const grayscaleUrl = `data:image/png;base64,${firstResult.grayscale_png_base64}`

  function downloadResult(result: ColorizeResponse) {
    const binary = atob(result.output_png_base64)
    const bytes = new Uint8Array(binary.length)
    for (let index = 0; index < binary.length; index += 1) {
      bytes[index] = binary.charCodeAt(index)
    }
    const blob = new Blob([bytes], { type: 'image/png' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `chromify-${result.model.id}.png`
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return (
    <section className="results" aria-labelledby="results-title">
      <div className="results-heading">
        <div>
          <span className="eyebrow">Result</span>
          <h2 id="results-title">
            {results.length === 1 ? 'Your colorized portrait' : `Compare ${results.length} model results`}
          </h2>
        </div>
        <button type="button" className="text-button" onClick={onReset}>Process another image</button>
      </div>

      <div className="result-meta" aria-label="Result metadata">
        {results.length === 1 ? (
          <>
            <span>Model: <strong>{firstResult.model.name}</strong></span>
            <span>Time: <strong>{firstResult.processing_duration_ms.toFixed(0)} ms</strong></span>
          </>
        ) : (
          <span>Models completed: <strong>{results.length}</strong></span>
        )}
        <span>
          Output: <strong>{firstResult.output.width} × {firstResult.output.height} PNG</strong>
        </span>
      </div>

      <div className="result-plates">
        <figure>
          <img src={croppedUrl} alt="Original photograph inside the confirmed 4:5 crop" />
          <figcaption><span>01</span> Original / 4:5 crop</figcaption>
        </figure>
        <figure>
          <img src={grayscaleUrl} alt="Cropped grayscale input" />
          <figcaption><span>02</span> Grayscale / input</figcaption>
        </figure>
        {results.map((result, index) => (
          <figure key={result.model.id}>
            <img
              src={`data:image/png;base64,${result.output_png_base64}`}
              alt={`Colorized result from ${result.model.name}`}
            />
            <figcaption>
              <span>{String(index + 3).padStart(2, '0')}</span>{' '}
              {result.model.name} · {result.processing_duration_ms.toFixed(0)} ms
            </figcaption>
            <button
              type="button"
              className="text-button result-download"
              onClick={() => downloadResult(result)}
            >
              Download PNG
            </button>
          </figure>
        ))}
      </div>

      {results.length === 1 ? (
        <div className="comparison-study">
          <div
            className="slider-comparison"
            style={{ '--position': `${position}%` } as CSSProperties}
          >
            <img className="slider-before" src={grayscaleUrl} alt="" />
            <div className="slider-after-wrap">
              <img
                className="slider-after"
                src={`data:image/png;base64,${firstResult.output_png_base64}`}
                alt=""
              />
            </div>
            <div className="slider-line" aria-hidden="true"><span /></div>
            <label className="visually-hidden" htmlFor="comparison-range">
              Before and after comparison position
            </label>
            <input
              id="comparison-range"
              className="comparison-range"
              type="range"
              min="0"
              max="100"
              value={position}
              onChange={(event) => setPosition(Number(event.target.value))}
            />
          </div>
          <div className="comparison-caption">
            <span className="eyebrow">Compare views</span>
            <h3>Grayscale and colorized.</h3>
            <p>Drag the divider to compare the grayscale input with the model's color estimate.</p>
          </div>
        </div>
      ) : (
        <p className="comparison-summary">
          Every output above uses the same crop and grayscale input. Download individual
          model results to compare or share them.
        </p>
      )}

      <p className="accuracy-note">Generated colors are an estimation, not a historical record.</p>
    </section>
  )
}
