import { useState } from 'react'
import type { ColorizeResponse } from '../types'

interface ResultsProps {
  croppedUrl: string
  result: ColorizeResponse
  onReset: () => void
}

export function Results({ croppedUrl, result, onReset }: ResultsProps) {
  const [position, setPosition] = useState(50)
  const grayscaleUrl = `data:image/png;base64,${result.grayscale_png_base64}`
  const colorUrl = `data:image/png;base64,${result.output_png_base64}`

  function downloadResult() {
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
          <span className="eyebrow">03 / The edition</span>
          <h2 id="results-title">An image, reimagined.</h2>
        </div>
        <button type="button" className="text-button" onClick={onReset}>Process another image</button>
      </div>

      <div className="result-meta" aria-label="Result metadata">
        <span>Model: <strong>{result.model.name}</strong></span>
        <span>Time: <strong>{result.processing_duration_ms.toFixed(0)} ms</strong></span>
        <span>Output: <strong>{result.output.width} × {result.output.height} PNG</strong></span>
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
        <figure>
          <img src={colorUrl} alt="Colorized result" />
          <figcaption><span>03</span> Colorized / {result.model.name}</figcaption>
        </figure>
      </div>

      <div className="comparison-study">
        <div className="slider-comparison" style={{ '--position': `${position}%` } as React.CSSProperties}>
          <img className="slider-before" src={grayscaleUrl} alt="" />
          <div className="slider-after-wrap">
            <img className="slider-after" src={colorUrl} alt="" />
          </div>
          <div className="slider-line" aria-hidden="true"><span /></div>
          <label className="visually-hidden" htmlFor="comparison-range">Before and after comparison position</label>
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
          <span className="eyebrow">04 / A closer comparison</span>
          <h3>From luminance<br />to interpretation.</h3>
          <p>Move the dividing line to compare the grayscale input with the model's color estimate. Both views use the same crop and frame.</p>
          <button type="button" className="editorial-button download-button" onClick={downloadResult}>
            Download colorized PNG
          </button>
        </div>
      </div>

      <p className="accuracy-note">Generated colors are an estimation, not a historical record.</p>
    </section>
  )
}
