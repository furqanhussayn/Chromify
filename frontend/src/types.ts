export interface ModelMetadata {
  id: string
  name: string
  description: string
  family: string
  status: 'available' | 'experimental' | 'unavailable'
  experimental: boolean
  default: boolean
  unavailable_reason?: string
}

export interface ModelsResponse {
  models: ModelMetadata[]
  default_model: string
}

export interface ColorizeResponse {
  output_png_base64: string
  grayscale_png_base64: string
  model: {
    id: string
    name: string
  }
  processing_duration_ms: number
  output: {
    width: number
    height: number
    mime_type: string
  }
  input_dimensions: {
    width: number
    height: number
  }
}
