import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import Cropper, { type Area } from 'react-easy-crop'

interface CropWorkspaceProps {
  onCropReady: (blob: Blob) => void
  onCropStart: () => void
  onReset: () => void
  disabled: boolean
}

async function createCroppedImage(imageUrl: string, pixels: Area): Promise<Blob> {
  const image = await new Promise<HTMLImageElement>((resolve, reject) => {
    const element = new Image()
    element.onload = () => resolve(element)
    element.onerror = () => reject(new Error('The image could not be prepared for cropping.'))
    element.src = imageUrl
  })

  const canvas = document.createElement('canvas')
  canvas.width = 128
  canvas.height = 160
  const context = canvas.getContext('2d')
  if (!context) throw new Error('Image cropping is not supported by this browser.')

  context.drawImage(
    image,
    pixels.x,
    pixels.y,
    pixels.width,
    pixels.height,
    0,
    0,
    128,
    160,
  )

  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('The crop could not be prepared.'))),
      'image/png',
      1,
    )
  })
}

export function CropWorkspace({ onCropReady, onCropStart, onReset, disabled }: CropWorkspaceProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [originalUrl, setOriginalUrl] = useState('')
  const [cropUrl, setCropUrl] = useState('')
  const [crop, setCrop] = useState({ x: 0, y: 0 })
  const [zoom, setZoom] = useState(1)
  const [pixels, setPixels] = useState<Area | null>(null)
  const [error, setError] = useState('')
  const [isDragging, setIsDragging] = useState(false)

  useEffect(() => () => {
    if (originalUrl) URL.revokeObjectURL(originalUrl)
  }, [originalUrl])

  useEffect(() => () => {
    if (cropUrl) URL.revokeObjectURL(cropUrl)
  }, [cropUrl])

  function acceptFile(nextFile: File) {
    setError('')
    const allowedTypes = ['image/jpeg', 'image/png', 'image/webp']
    const allowedExtensions = /\.(jpe?g|png|webp)$/i
    if (!allowedTypes.includes(nextFile.type) || !allowedExtensions.test(nextFile.name)) {
      setError('Choose a JPG, JPEG, PNG or WebP image.')
      return
    }
    if (nextFile.size > 10 * 1024 * 1024) {
      setError('The image exceeds the 10 MB upload limit.')
      return
    }

    const url = URL.createObjectURL(nextFile)
    if (originalUrl) URL.revokeObjectURL(originalUrl)
    if (cropUrl) URL.revokeObjectURL(cropUrl)
    setCropUrl('')
    onCropStart()
    setFile(nextFile)
    setOriginalUrl(url)
    setCrop({ x: 0, y: 0 })
    setZoom(1)
  }

  function handleInput(event: ChangeEvent<HTMLInputElement>) {
    const nextFile = event.target.files?.[0]
    if (nextFile) acceptFile(nextFile)
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragging(false)
    const nextFile = event.dataTransfer.files?.[0]
    if (nextFile) acceptFile(nextFile)
  }

  async function confirmCrop() {
    if (!originalUrl || !pixels) {
      setError('Reposition the 4:5 crop before confirming.')
      return
    }
    try {
      setError('')
      const blob = await createCroppedImage(originalUrl, pixels)
      if (cropUrl) URL.revokeObjectURL(cropUrl)
      setCropUrl(URL.createObjectURL(blob))
      onCropReady(blob)
    } catch (cropError) {
      setError(cropError instanceof Error ? cropError.message : 'The crop could not be prepared.')
    }
  }

  function clearWorkspace() {
    if (originalUrl) URL.revokeObjectURL(originalUrl)
    if (cropUrl) URL.revokeObjectURL(cropUrl)
    setFile(null)
    setOriginalUrl('')
    setCropUrl('')
    setPixels(null)
    setError('')
    if (inputRef.current) inputRef.current.value = ''
    onReset()
  }

  return (
    <section className="workspace-column image-column" aria-labelledby="image-input-title">
      <div className="section-heading">
        <span>01</span>
        <h2 id="image-input-title">Image input</h2>
      </div>

      {!originalUrl ? (
        <div
          className={`drop-zone ${isDragging ? 'is-dragging' : ''}`}
          onDragEnter={(event) => { event.preventDefault(); setIsDragging(true) }}
          onDragOver={(event) => event.preventDefault()}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
        >
          <span className="upload-icon" aria-hidden="true">↑</span>
          <h3>Bring a photograph.</h3>
          <p>Choose an image to crop before colorizing.</p>
          <button type="button" className="editorial-button" onClick={() => inputRef.current?.click()}>
            Browse files
          </button>
          <p className="drop-hint">JPG, PNG or WebP · Up to 10 MB</p>
        </div>
      ) : (
        <>
          <div className="crop-shell">
            <Cropper
              image={originalUrl}
              crop={crop}
              zoom={zoom}
              aspect={4 / 5}
              onCropChange={setCrop}
              onZoomChange={setZoom}
              onCropComplete={(_, croppedAreaPixels) => setPixels(croppedAreaPixels)}
              showGrid
              objectFit="contain"
            />
          </div>

          <div className="crop-controls">
            <label htmlFor="zoom-range">
              <span>Zoom</span>
              <input
                id="zoom-range"
                type="range"
                min={1}
                max={3}
                step={0.01}
                value={zoom}
                onChange={(event) => setZoom(Number(event.target.value))}
              />
            </label>
            <button type="button" className="text-button" onClick={() => inputRef.current?.click()} disabled={disabled}>
              Replace
            </button>
          </div>

          <div className="crop-confirmation">
            {cropUrl && (
              <figure className="crop-preview">
                <img src={cropUrl} alt="Preview of the confirmed 128 by 160 crop" />
                <figcaption>128 × 160 crop</figcaption>
              </figure>
            )}
            <div>
              <p className="filename">{file?.name}</p>
              <button type="button" className="editorial-button" onClick={confirmCrop} disabled={disabled}>
                Confirm 4:5 crop
              </button>
              <button type="button" className="text-button clear-button" onClick={clearWorkspace} disabled={disabled}>
                Remove image
              </button>
            </div>
          </div>
        </>
      )}

      {error && <p className="inline-error" role="alert">{error}</p>}
      <input
        ref={inputRef}
        className="visually-hidden"
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        onChange={handleInput}
      />
    </section>
  )
}
