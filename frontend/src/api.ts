import type { ColorizeResponse, ModelsResponse } from './types'

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse> {
  const response = await fetch(`${API_BASE_URL}/api/models`, { signal })
  if (!response.ok) {
    throw new Error('The model journal could not be reached.')
  }
  return response.json()
}

export async function colorizeImage(
  croppedBlob: Blob,
  modelId: string,
  signal?: AbortSignal,
): Promise<ColorizeResponse> {
  const formData = new FormData()
  formData.append('file', croppedBlob, 'chromify-crop.png')
  formData.append('model_id', modelId)

  const response = await fetch(`${API_BASE_URL}/api/colorize`, {
    method: 'POST',
    body: formData,
    signal,
  })

  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = payload?.detail
    throw new Error(typeof detail === 'string' ? detail : 'Colorization could not be completed.')
  }
  return payload as ColorizeResponse
}

export function base64PngDataUrl(base64: string): string {
  return `data:image/png;base64,${base64}`
}
