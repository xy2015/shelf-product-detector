import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 180000,
})

export interface Sku {
  id: number
  sku_id: string
  name: string
  category: string
  brand: string
  threshold: number
  reference_image: string
  reference_url: string
  retail_price: number
  width_cm: number
  height_cm: number
  expected_aspect_ratio: number | null
  created_at: string | null
  updated_at: string | null
}

export interface Detection {
  sku_id: string
  sku_name: string
  x: number
  y: number
  w: number
  h: number
  score: number
  bbox: number[]
  xyxy: number[]
  center: number[]
  layer: number | null
  row: number | null
}

export interface SkuSummary {
  sku_id: string
  sku_name: string
  count: number
  share: number
  mean_score: number
  layers: number[]
}

export interface DimensionScore {
  key: string
  label: string
  score: number
  status: string
  issue_count: number
  issues: Array<Record<string, unknown>>
}

export interface DetectionResult {
  record_id: number
  image_url: string
  result_image_url: string
  backend: string
  threshold: number
  elapsed_ms: number
  detection_count: number
  total_score: number
  grade: string
  scores: Record<string, number>
  dimensions: Record<string, DimensionScore>
  row_count: number
  layer_count: number
  sku_summary: SkuSummary[]
  detections: Detection[]
  warnings: string[]
  params: Record<string, unknown>
}

export interface DetectionRecord {
  id: number
  image_url: string
  result_image_url: string
  backend: string
  threshold: number
  detection_count: number
  total_score: number
  grade: string
  scores: Record<string, number>
  elapsed_ms: number
  created_at: string
  detail?: Record<string, any>
}

export interface Statistics {
  total_detections: number
  today_detections: number
  avg_total_score: number
  avg_scores: Record<string, number>
  grade_buckets: Record<string, number>
  avg_detection_count: number
  sku_count: number
  top_skus: Array<{ sku_id: string; sku_name: string; count: number; images: number }>
  trend: Array<{ id: number; total_score: number; grade: string; created_at: string }>
  backends: string[]
  default_backend: string
}

export interface TrainingStatus {
  images: number
  labeled_images: number
  boxes: number
  classes: number
  dataset_yaml: string | null
  weights: string | null
  exported_onnx: string | null
  ultralytics: boolean
  base_model: string
  jobs: TrainingJob[]
  running_jobs: number
}

export interface TrainingJob {
  id: number
  kind: string
  status: string
  params: Record<string, unknown>
  command: string
  log_path: string
  returncode: number | null
  message: string | null
  created_at: string
  updated_at: string
}

export const uploadApi = {
  uploadImage(file: File) {
    const form = new FormData()
    form.append('file', file)
    return api.post<{ filename: string; filepath: string; url: string; size: number; width: number; height: number }>(
      '/upload/image',
      form
    )
  },
}

export const detectionApi = {
  run(imagePath: string, threshold?: number | null, backend?: string) {
    return api.post<DetectionResult>('/detection/run', {
      image_path: imagePath,
      threshold: threshold ?? null,
      backend: backend ?? null,
    })
  },
  demo() {
    return api.post<DetectionResult>('/detection/demo')
  },
  history(skip = 0, limit = 20) {
    return api.get<DetectionRecord[]>('/detection/history', { params: { skip, limit } })
  },
  record(recordId: number) {
    return api.get<DetectionRecord>(`/detection/record/${recordId}`)
  },
  remove(recordId: number) {
    return api.delete(`/detection/record/${recordId}`)
  },
  backends() {
    return api.get<{ backends: string[]; default: string; onnx_model: string | null }>('/detection/backends')
  },
}

export const skusApi = {
  list() {
    return api.get<Sku[]>('/skus')
  },
  validate() {
    return api.get<{ ok: boolean; sku_count: number; problems: string[] }>('/skus/validate')
  },
  seedDemo() {
    return api.post<{ created: number; shelf_url?: string }>('/skus/seed-demo')
  },
  uploadReference(file: File) {
    const form = new FormData()
    form.append('file', file)
    return api.post<{ reference_image: string; reference_url: string; expected_aspect_ratio: number }>(
      '/skus/reference',
      form
    )
  },
  create(payload: Record<string, unknown>) {
    return api.post<Sku>('/skus', payload)
  },
  update(skuId: string, payload: Record<string, unknown>) {
    return api.put<Sku>(`/skus/${skuId}`, payload)
  },
  replaceReference(skuId: string, file: File) {
    const form = new FormData()
    form.append('file', file)
    return api.post<Sku>(`/skus/${skuId}/reference`, form)
  },
  remove(skuId: string) {
    return api.delete(`/skus/${skuId}`)
  },
}

export const reportApi = {
  statistics() {
    return api.get<Statistics>('/report/statistics')
  },
  exportRecordsUrl() {
    return '/api/report/export/records.csv'
  },
  exportRecordUrl(recordId: number, fmt: 'csv' | 'json') {
    return `/api/report/export/record/${recordId}?fmt=${fmt}`
  },
}

export interface LabelBox {
  cls: number
  cx: number
  cy: number
  w: number
  h: number
}

export const annotateApi = {
  classes() {
    return api.get<{ classes: string[]; source: string; count: number }>('/annotate/classes')
  },
  images() {
    return api.get<{ images: string[] }>('/annotate/images')
  },
  imageUrl(name: string) {
    return `/api/annotate/image/${encodeURIComponent(name)}`
  },
  stats() {
    return api.get<{ images: number; labeled_images: number; boxes: number; classes: number }>('/annotate/stats')
  },
  labels(name: string) {
    return api.get<{ boxes: LabelBox[]; path: string }>(`/annotate/labels/${encodeURIComponent(name)}`)
  },
  saveLabels(name: string, boxes: LabelBox[]) {
    return api.post<{ ok: boolean; path: string; count: number }>(
      `/annotate/labels/${encodeURIComponent(name)}`,
      { boxes }
    )
  },
  fromRecord(recordId: number) {
    return api.post<{ name: string; boxes: number; skipped_classes: string[] }>(
      `/annotate/from-record/${recordId}`
    )
  },
  uploadDatasetImage(file: File) {
    const form = new FormData()
    form.append('file', file)
    return api.post<{ name: string; url: string; width: number; height: number }>('/annotate/upload', form)
  },
}

export const trainingApi = {
  status() {
    return api.get<TrainingStatus>('/training/status')
  },
  prepare(valRatio = 0.2) {
    return api.post<{
      dataset_yaml: string
      classes: string[]
      train_images: number
      val_images: number
      labeled_images: number
      total_images: number
      problems: string[]
    }>('/training/prepare', { val_ratio: valRatio })
  },
  train(payload: Record<string, unknown>) {
    return api.post<TrainingJob>('/training/train', payload)
  },
  exportOnnx(payload: Record<string, unknown>) {
    return api.post<TrainingJob>('/training/export', payload)
  },
  jobs() {
    return api.get<TrainingJob[]>('/training/jobs')
  },
  jobLog(jobId: number) {
    return api.get<{ id: number; status: string; returncode: number | null; log: string }>(
      `/training/jobs/${jobId}/log`
    )
  },
}

export default api