import type { ModelMetadata } from '../types'

interface ModelSelectionProps {
  models: ModelMetadata[]
  selectedId: string
  compareAll: boolean
  availableModelCount: number
  loading: boolean
  error: string
  onSelect: (id: string) => void
  onCompareAll: () => void
  onSubmit: () => void
  canSubmit: boolean
  processing: boolean
}

export function ModelSelection({
  models,
  selectedId,
  compareAll,
  availableModelCount,
  loading,
  error,
  onSelect,
  onCompareAll,
  onSubmit,
  canSubmit,
  processing,
}: ModelSelectionProps) {
  return (
    <section className="workspace-column model-column" aria-labelledby="model-selection-title">
      <div className="section-heading">
        <span>02</span>
        <h2 id="model-selection-title">Choose model(s)</h2>
      </div>

      {loading ? (
        <p className="model-state">Loading models…</p>
      ) : error ? (
        <p className="inline-error" role="alert">{error}</p>
      ) : (
        <div className="model-list" role="radiogroup" aria-label="Colorization models">
          <button
            type="button"
            role="radio"
            aria-checked={compareAll}
            className={`model-row compare-all-row ${compareAll ? 'is-selected' : ''}`}
            onClick={onCompareAll}
            disabled={availableModelCount === 0 || processing}
          >
            <span className="model-radio" aria-hidden="true">{compareAll ? '✓' : ''}</span>
            <span className="model-copy">
              <span className="model-name-line">
                <strong>Compare all available</strong>
                <span className="model-status">{availableModelCount} ready</span>
              </span>
              <span className="model-description">
                Run each available model on the same crop and compare the results.
              </span>
            </span>
          </button>
          {models.map((model) => {
            const unavailable = model.status === 'unavailable'
            const selected = !compareAll && selectedId === model.id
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
                <span className="model-radio" aria-hidden="true">{selected ? '✓' : ''}</span>
                <span className="model-copy">
                  <span className="model-name-line">
                    <strong>{model.name}</strong>
                    <span
                      className={`model-status ${
                        unavailable ? 'is-unavailable' : model.experimental ? 'is-experimental' : ''
                      }`}
                    >
                      {unavailable ? 'Unavailable' : model.experimental ? 'Experimental' : 'Ready'}
                    </span>
                  </span>
                  <span className="model-description">{model.description}</span>
                  <span className="model-meta">{model.family}</span>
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
        {processing
          ? 'Colorizing…'
          : compareAll
            ? `Compare ${availableModelCount} models`
            : 'Colorize this image'}
      </button>
    </section>
  )
}
