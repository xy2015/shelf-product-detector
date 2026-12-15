<template>
  <div>
    <el-row :gutter="16">
      <el-col :xs="12" :sm="12" :md="6" v-for="card in cards" :key="card.label">
        <el-card shadow="hover">
          <div class="metric-label">{{ card.label }}</div>
          <div class="metric-value">{{ card.value }}</div>
          <div class="muted">{{ card.hint }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16" style="margin-top: 16px">
      <el-col :xs="24" :md="12">
        <el-card shadow="never">
          <template #header>
            <div class="card-header">
              <span>1. 生成数据集</span>
              <el-tag size="small" :type="status.ultralytics ? 'success' : 'info'">
                ultralytics {{ status.ultralytics ? '已安装' : '未安装' }}
              </el-tag>
            </div>
          </template>
          <p class="muted">
            从「标注工具」的图片与标签生成 train/val 划分和 dataset.yaml，类别顺序取 dataset/classes.txt（缺失时取 SKU 库）。
          </p>
          <div class="inline">
            <span class="field-label">验证集比例</span>
            <el-slider v-model="valRatio" :min="0.05" :max="0.5" :step="0.05" show-input :show-input-controls="false" style="flex: 1" />
            <el-button type="primary" :loading="preparing" @click="prepare">生成</el-button>
          </div>
          <el-descriptions :column="1" size="small" border style="margin-top: 12px">
            <el-descriptions-item label="dataset.yaml">{{ status.dataset_yaml || '未生成' }}</el-descriptions-item>
            <el-descriptions-item label="训练权重">{{ status.weights || '未训练' }}</el-descriptions-item>
            <el-descriptions-item label="ONNX">{{ status.exported_onnx || '未导出' }}</el-descriptions-item>
          </el-descriptions>
        </el-card>

        <el-card shadow="never" style="margin-top: 16px">
          <template #header><span>3. 导出 ONNX（供 onnx 后端使用）</span></template>
          <div class="inline">
            <span class="field-label">输入尺寸</span>
            <el-input-number v-model="exportForm.imgsz" :min="320" :max="1280" :step="32" size="small" />
            <span class="field-label">opset</span>
            <el-input-number v-model="exportForm.opset" :min="9" :max="20" size="small" />
            <el-button :loading="exporting" @click="exportOnnx">导出</el-button>
          </div>
          <p class="muted" style="margin-top: 8px">
            导出后把 <code>backend/exports/model.onnx</code> 配到 <code>ONNX_MODEL_PATH</code>，即可在「商品检测」切换 onnx 后端。
          </p>
        </el-card>
      </el-col>

      <el-col :xs="24" :md="12">
        <el-card shadow="never">
          <template #header><span>2. 微调 YOLOv8</span></template>
          <el-form :model="trainForm" label-width="88px" size="small">
            <el-form-item label="基础权重">
              <el-input v-model="trainForm.model" />
            </el-form-item>
            <el-form-item label="epochs">
              <el-input-number v-model="trainForm.epochs" :min="1" :max="1000" />
            </el-form-item>
            <el-form-item label="imgsz">
              <el-input-number v-model="trainForm.imgsz" :min="160" :max="2048" :step="32" />
            </el-form-item>
            <el-form-item label="batch">
              <el-input-number v-model="trainForm.batch" :min="1" :max="256" />
            </el-form-item>
            <el-form-item label="device">
              <el-select v-model="trainForm.device" style="width: 160px">
                <el-option label="cpu" value="cpu" />
                <el-option label="0 (GPU)" value="0" />
              </el-select>
            </el-form-item>
          </el-form>
          <el-button type="primary" :loading="training" :disabled="!status.ultralytics" @click="startTrain">
            开始训练
          </el-button>
          <span v-if="!status.ultralytics" class="muted" style="margin-left: 10px">
            需先安装 backend/ml-requirements.txt
          </span>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" style="margin-top: 16px">
      <template #header>
        <div class="card-header">
          <span>训练任务</span>
          <el-button size="small" @click="load">刷新</el-button>
        </div>
      </template>
      <el-table :data="jobs" size="small">
        <el-table-column prop="id" label="#" width="60" />
        <el-table-column prop="kind" label="类型" width="90" />
        <el-table-column label="状态" width="110">
          <template #default="{ row }">
            <el-tag size="small" :type="statusType(row.status)">{{ row.status }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="returncode" label="退出码" width="90" align="right" />
        <el-table-column label="命令" show-overflow-tooltip>
          <template #default="{ row }"><code>{{ row.command }}</code></template>
        </el-table-column>
        <el-table-column label="创建时间" width="170">
          <template #default="{ row }">{{ formatTime(row.created_at) }}</template>
        </el-table-column>
        <el-table-column label="操作" width="100">
          <template #default="{ row }">
            <el-button link type="primary" @click="showLog(row.id)">日志</el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-empty v-if="!jobs.length" description="还没有任务" :image-size="70" />
    </el-card>

    <el-dialog v-model="logVisible" title="任务日志" width="820px">
      <pre class="log">{{ log }}</pre>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { trainingApi } from '@/api'
import type { TrainingJob, TrainingStatus } from '@/api'

const status = ref<TrainingStatus>({
  images: 0,
  labeled_images: 0,
  boxes: 0,
  classes: 0,
  dataset_yaml: null,
  weights: null,
  exported_onnx: null,
  ultralytics: false,
  base_model: 'yolov8n.pt',
  jobs: [],
  running_jobs: 0,
})
const jobs = ref<TrainingJob[]>([])
const valRatio = ref(0.2)
const preparing = ref(false)
const training = ref(false)
const exporting = ref(false)
const logVisible = ref(false)
const log = ref('')

const trainForm = ref({ model: 'yolov8n.pt', epochs: 50, imgsz: 640, batch: 16, device: 'cpu' })
const exportForm = ref({ imgsz: 640, opset: 12 })

const cards = computed(() => [
  { label: '数据集图片', value: status.value.images, hint: `已标注 ${status.value.labeled_images}` },
  { label: '标注框', value: status.value.boxes, hint: 'YOLO 标签行数' },
  { label: '类别', value: status.value.classes, hint: 'classes.txt / SKU 库' },
  { label: '运行中任务', value: status.value.running_jobs, hint: '每秒自动刷新' },
])

let timer: number | undefined

function statusType(value: string) {
  if (value === 'succeeded') return 'success'
  if (value === 'failed') return 'danger'
  if (value === 'running') return 'warning'
  return 'info'
}

function formatTime(value: string) {
  return value ? value.replace('T', ' ').slice(0, 19) : ''
}

async function load() {
  const [statusRes, jobsRes] = await Promise.all([trainingApi.status(), trainingApi.jobs()])
  status.value = statusRes.data
  jobs.value = jobsRes.data
}

async function prepare() {
  preparing.value = true
  try {
    const { data } = await trainingApi.prepare(valRatio.value)
    ElMessage.success(`数据集已生成：train ${data.train_images} / val ${data.val_images}`)
    if (data.problems.length) {
      ElMessage.warning(`有 ${data.problems.length} 条标签被跳过，详见日志`)
    }
    load()
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '生成失败')
  } finally {
    preparing.value = false
  }
}

async function startTrain() {
  training.value = true
  try {
    await trainingApi.train({ ...trainForm.value })
    ElMessage.success('训练任务已提交，可持续观察日志')
    load()
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '训练启动失败')
  } finally {
    training.value = false
  }
}

async function exportOnnx() {
  exporting.value = true
  try {
    await trainingApi.exportOnnx({ ...exportForm.value })
    ElMessage.success('导出任务已提交')
    load()
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '导出启动失败')
  } finally {
    exporting.value = false
  }
}

async function showLog(jobId: number) {
  const { data } = await trainingApi.jobLog(jobId)
  log.value = data.log || '（日志为空）'
  logVisible.value = true
}

onMounted(() => {
  load()
  timer = window.setInterval(() => {
    if (status.value.running_jobs > 0 || jobs.value.some((job) => job.status === 'running')) load()
  }, 5000)
})

onUnmounted(() => {
  if (timer) window.clearInterval(timer)
})
</script>

<style scoped>
.metric-label { font-size: 13px; color: #909399; }
.metric-value { font-size: 28px; font-weight: 600; color: #303133; margin: 4px 0; }
.card-header { display: flex; align-items: center; justify-content: space-between; }
.inline { display: flex; align-items: center; gap: 10px; }
.field-label { font-size: 13px; color: #606266; white-space: nowrap; }
.muted { color: #909399; font-size: 12px; }
.log {
  background: #1f2430; color: #d5dae5; padding: 14px; border-radius: 6px;
  max-height: 520px; overflow: auto; font-size: 12px; line-height: 1.6;
  font-family: 'Cascadia Mono', Consolas, monospace; white-space: pre-wrap;
}
code { background: #f5f5f5; padding: 1px 5px; border-radius: 3px; font-size: 12px; }
</style>