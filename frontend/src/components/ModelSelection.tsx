import type { ModelMetadata } from '../types'

interface ModelSelectionProps {
  models: ModelMetadata[]
  selectedId: string
  loading: boolean
  error: string
  onSelect: (id: string) => void
  onSubmit: () => void
  canSubmit: boolean
  processing: boolean
}

export function ModelSelection({
  models,
  selectedId,
  loading,
  error,
  onSelect,
  onSubmit,
  canSubmit,
  processing,
}: ModelSelectionProps) {
  return (
    <section className="workspace-column model-column" aria-labelledby="model-selection-title">
      <div className="section-heading">
        <span>02</span>
        <h2 id="model-selection-title">Choose a method</h2>
      </div>

      {loading ? (
        <p className="model-state">Opening the model register…</p>
      ) : error ? (
        <p className="inline-error" role="alert">{error}</p>
      ) : (
        <div className="model-list" role="radiogroup" aria-label="Colorization models">
          {models.map((model) => {
            const unavailable = model.status === 'unavailable'
            const selected = selectedId === model.id
            return (
              <button
                key={model.id}
                type="button"
                role="radio"
                aria-checked={selected}
                className={`model-row ${selected ? 'is-selected' : ''} ${unavailable ? 'is-unavailable' : ''}`}
                onClick={() => onSelect(model.id)}
                disabled={unavailable || processing}
              >
                <span className="model-index" aria-hidden="true">
                  {selected ? '●' : '○'}
                </span>
                <span className="model-copy">
                  <span className="model-name-line">
                    <strong>{model.name}</strong>
                    {model.experimental && <em className="experimental-label">Experimental</em>}
                  </span>
                  <span className="model-description">{model.description}</span>
                  <span className="model-meta">{model.family} / {model.status}</span>
                  {unavailable && model.unavailable_reason && (
                    <span className="model-meta unavailable-reason">{model.unavailable_reason}</span>
                  )}
                </span>
              </button>
            )
          })}
        </div>
      )}

      <button
        type="button"
        className="chromify-button"
        onClick={onSubmit}
        disabled={!canSubmit || processing}
      >
        {processing ? 'Developing your image…' : 'Chromify this image'}
      </button>
    </section>
  )
}
