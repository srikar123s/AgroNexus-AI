import { useEffect, useRef, useState } from 'react'
import { ArrowRight, Camera, ImagePlus, Leaf, ScanLine } from 'lucide-react'
import { api } from '../api'
import { PageHeading } from './Workspace'

const photoTypes = 'image/jpeg,image/png,image/webp'

const resultCopy = {
  possible_problem: ['Possible signs of a problem', 'The photo showed signs similar to these problems. Ask a local crop adviser to confirm before treating the plant.'],
  healthy_appearance: ['Looks healthy in this photo', 'The model found a healthy-looking part of the plant. A photo can miss problems elsewhere on the plant or ones that have yet to show.'],
  unclear: ['Couldn’t tell from this photo', 'Try another close-up of the affected part in daylight. If the signs persist, show the plant to a local crop adviser.'],
}

export default function PlantHealth({ preferredCrop, cultivationId, onDetach, onBackToCrop, onOpenAdvisor }) {
  const [catalog, setCatalog] = useState(null)
  const [catalogError, setCatalogError] = useState('')
  const [retry, setRetry] = useState(0)
  const [crop, setCrop] = useState('')
  const [photo, setPhoto] = useState(null)
  const [preview, setPreview] = useState('')
  const [camera, setCamera] = useState(null)
  const [openingCamera, setOpeningCamera] = useState(false)
  const [videoReady, setVideoReady] = useState(false)
  const [result, setResult] = useState(null)
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState('')
  const cameraGeneration = useRef(0)
  const stream = useRef(null)
  const video = useRef(null)
  const nativeCamera = useRef(null)
  const upload = useRef(null)
  const request = useRef(null)
  const resultPanel = useRef(null)

  useEffect(() => {
    let current = true
    api.getPlantHealthCrops().then((data) => {
      if (!current) return
      setCatalog(data)
      const value = preferredCrop?.trim().toLowerCase()
      const preferred = { eggplant: 'brinjal', chili: 'chilli' }[value] ?? value
      const match = data.crops.find((item) =>
        item.available && (item.id === preferred || item.name.toLowerCase() === preferred))
      if (match) setCrop(match.id)
    }).catch((err) => {
      if (current) setCatalogError(err.message)
    })
    return () => { current = false }
  }, [preferredCrop, retry])

  useEffect(() => {
    if (!photo) {
      setPreview('')
      return
    }
    const url = URL.createObjectURL(photo)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [photo])

  useEffect(() => {
    if (camera && video.current) video.current.srcObject = camera
  }, [camera])

  useEffect(() => {
    if (result) resultPanel.current?.focus()
  }, [result])

  useEffect(() => () => {
    cameraGeneration.current += 1
    stream.current?.getTracks().forEach((track) => track.stop())
    request.current?.abort()
  }, [])

  function selectPhoto(file) {
    if (!file) return
    setError('')
    setResult(null)
    if ((file.type && !photoTypes.split(',').includes(file.type)) || file.size > catalog.max_photo_bytes) {
      setPhoto(null)
      setError('Choose a JPG, PNG, or WebP photo smaller than 12 MB.')
      return
    }
    setPhoto(file)
  }

  function onFile(event) {
    selectPhoto(event.target.files?.[0])
    event.target.value = ''
  }

  function closeCamera() {
    cameraGeneration.current += 1
    stream.current?.getTracks().forEach((track) => track.stop())
    stream.current = null
    setCamera(null)
    setOpeningCamera(false)
    setVideoReady(false)
  }

  async function openCamera() {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      nativeCamera.current?.click()
      return
    }
    const generation = ++cameraGeneration.current
    setOpeningCamera(true)
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false })
      if (generation !== cameraGeneration.current) {
        media.getTracks().forEach((track) => track.stop())
        return
      }
      stream.current = media
      setCamera(media)
    } catch {
      if (generation === cameraGeneration.current) {
        setError('Couldn’t open the camera. Allow camera access, or choose a photo from your device.')
      }
    } finally {
      if (generation === cameraGeneration.current) setOpeningCamera(false)
    }
  }

  function takePhoto() {
    const frame = video.current
    if (!frame?.videoWidth || !frame.videoHeight) return
    const canvas = document.createElement('canvas')
    const scale = Math.min(1, 1600 / Math.max(frame.videoWidth, frame.videoHeight))
    canvas.width = Math.round(frame.videoWidth * scale)
    canvas.height = Math.round(frame.videoHeight * scale)
    const context = canvas.getContext('2d')
    if (!context) {
      setError('Couldn’t capture the picture. Choose a photo from your device.')
      return
    }
    context.drawImage(frame, 0, 0, canvas.width, canvas.height)
    closeCamera()
    const generation = cameraGeneration.current
    canvas.toBlob((blob) => {
      if (generation !== cameraGeneration.current) return
      if (blob) selectPhoto(blob)
      else setError('Couldn’t capture the picture. Try again or choose a photo.')
    }, 'image/jpeg', 0.9)
  }

  async function submit(event) {
    event.preventDefault()
    if (!crop || !photo || checking) return
    setChecking(true)
    setError('')
    setResult(null)
    const controller = new AbortController()
    request.current = controller
    try {
      setResult(await api.checkPlantPhoto(crop, photo, controller.signal, cultivationId))
    } catch (err) {
      if (!controller.signal.aborted) setError(err.message)
    } finally {
      if (!controller.signal.aborted) setChecking(false)
    }
  }

  const available = catalog?.crops.some((item) => item.available)
  const copy = result && resultCopy[result.status]

  return (
    <div className="page-stack">
      <PageHeading title="Plant health" description="Check a photo for possible signs of disease or pests." />
      {catalogError && (
        <div className="notice notice-error" role="alert"><p>{catalogError}</p>
          <button className="text-button" type="button" onClick={() => {
            setCatalogError('')
            setRetry((value) => value + 1)
          }}>Try again</button>
        </div>
      )}
      {!catalog && !catalogError && <p className="panel loading" role="status">Loading the crops we can check…</p>}
      {catalog && !available && <p className="notice">Photo checks are unavailable on this server right now.</p>}
      {available && cultivationId && !crop && (
        <div className="notice notice-caution">
          <p>Photo checks are unavailable for {preferredCrop} on this planting.</p>
          <button className="text-button" type="button" onClick={onDetach}>Check a different crop</button>
        </div>
      )}
      {available && (!cultivationId || crop) && <form className="panel form-stack plant-photo-form" onSubmit={submit}>
        <label>What crop is in the photo?
          <select required value={crop} disabled={checking || !!cultivationId} onChange={(event) => {
            setCrop(event.target.value)
            setError('')
            setResult(null)
          }}>
            <option value="">Choose a crop</option>
            {catalog.crops.map((item) => <option key={item.id} value={item.id} disabled={!item.available}>{item.name}{item.available ? '' : ' · Check unavailable'}</option>)}
          </select>
        </label>
        <p className="field-help">
          Currently supported photo-check crops ({catalog.crops.filter((item) => item.available).length}):{' '}
          {catalog.crops.filter((item) => item.available).map((item) => item.name).join(', ')}.
        </p>
        {cultivationId && <p className="field-help">The finding will be saved to this planting. The photo itself is processed without being saved.</p>}
        <p className="muted">Take a sharp close-up of the leaf or fruit you want checked. Use daylight and keep the affected part in view.</p>
        <input ref={upload} type="file" accept={photoTypes} hidden onChange={onFile} />
        <input ref={nativeCamera} type="file" accept="image/*" capture="environment" hidden onChange={onFile} />
        {camera ? (
          <div className="form-stack">
            <video ref={video} aria-label="Camera preview" className="plant-photo" autoPlay muted playsInline onLoadedData={() => setVideoReady(true)} />
            <div className="form-actions">
              <button className="btn btn-primary" type="button" disabled={!videoReady} onClick={takePhoto}><Camera size={18} /> Take picture</button>
              <button className="btn btn-secondary" type="button" onClick={closeCamera}>Close camera</button>
            </div>
          </div>
        ) : (
          <div className="form-actions">
            <button className="btn btn-secondary" type="button" disabled={checking || openingCamera} onClick={openCamera}><Camera size={18} /> {openingCamera ? 'Opening camera…' : 'Take a photo'}</button>
            <button className="btn btn-secondary" type="button" disabled={checking || openingCamera} onClick={() => upload.current?.click()}><ImagePlus size={18} /> Choose a photo</button>
          </div>
        )}
        {preview && !camera && <img className="plant-photo" src={preview} alt="Selected plant photo" />}
        {error && <p className="notice notice-error" role="alert">{error}</p>}
        <div className="form-actions">
          <button className="btn btn-primary" type="submit" disabled={!crop || !photo || checking || !!camera || openingCamera}>
            <ScanLine size={18} /> {checking ? 'Checking photo…' : 'Check photo'}
          </button>
          {checking && <span role="status">This may take a moment.</span>}
        </div>
      </form>}
      {copy && <section ref={resultPanel} tabIndex={-1} className="panel form-stack plant-photo-form" aria-label="Photo check result">
        <div className="panel-title"><span className="panel-icon"><Leaf size={19} /></span><h2>{copy[0]}</h2></div>
        {result.quality?.low_quality_warning && (
          <p className="notice notice-caution" role="status">{result.quality.low_quality_warning}</p>
        )}
        {result.findings.length > 0 && <ul className="plant-findings">{result.findings.map(({ name }) => <li key={name}>{name}</li>)}</ul>}
        <p>{copy[1]}</p>
        {result.severity && (
          <div className="notice">
            <p>
              <strong>Severity assessment:</strong>{' '}
              {String(result.severity.severity_level).replaceAll('_', ' ')}
              {result.severity.estimated_visible_affected_pct != null
                ? ` (${result.severity.estimated_visible_affected_pct}% visible leaf area)`
                : ''}
            </p>
            <small className="field-help">{result.severity.confidence_or_uncertainty}</small>
            {result.severity.management_guidance && (
              <p className="muted" style={{ marginTop: 6 }}><strong>Suggested next step:</strong> {result.severity.management_guidance}</p>
            )}
          </div>
        )}
        <div className="form-actions">
          {onOpenAdvisor && (
            <button className="btn btn-primary" type="button" onClick={() => onOpenAdvisor(result)}>
              Get next step in Field advisor <ArrowRight size={17} />
            </button>
          )}
          {result.check_id && (
            <button className="btn btn-secondary" type="button" onClick={onBackToCrop}>Back to my crop</button>
          )}
        </div>
      </section>}
    </div>
  )
}
