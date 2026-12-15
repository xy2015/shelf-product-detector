<template>
  <el-row :gutter="16">
    <el-col :xs="24" :md="8">
      <el-card shadow="never">
        <template #header><span>1. 选择货架图片</span></template>

        <el-upload
          drag
          :auto-upload="false"
          :show-file-list="false"
          :on-change="onFileChange"
          accept=".jpg,.jpeg,.png,.bmp,.webp"
        >
          <el-icon class="el-icon--upload"><UploadFilled /></el-icon>
          <div class="el-upload__text">拖拽图片到此处，或<em>点击选择</em></div>
          <template #tip>
            <div class="muted">支持 jpg / png / bmp / webp，单张不超过 25 MB</div>
          </template>
        </el-upload>

        <div v-if="previewUrl" class="preview">
          <el-image :src="previewUrl" fit="contain" style="width: 100%; height: 220px" :preview-src-list="[previewUrl]" preview-teleported />
          <div class="muted">{{ sourceName }}</div>
        </div>

        <el-divider content-position="left">检测参数</el-divider>

        <div class="field">
          <span class="field-label">相似度阈值</span>
          <el-slider v-model="threshold" :min="0.4" :max="0.95" :step="0.01" show-input :show-input-controls="false" />
        </div>
        <div class="field">
          <span class="field-label">检测后端</span>
          <el-select v-model="backend" style="width: 100%">
            <el-option v-for="item in backends" :key="item" :label="backendLabel(item)" :value="item" />
          </el-select>
        </div>

        <div class="actions">
          <el-button type="primary" :loading="running" :disabled="!filePath" @click="run">
            开始检测
          </el-button>
          <el-button :loading="running" @click="runDemo">演示图片</el-button>
          <el-button link @click="reset">清空</el-button>
        </div>
      </el-card>

      <el-card v-if="result" shadow="never" style="margin-top: 16px">
        <template #header><span>陈列评分</span></template>
        <div class="score-head">
          <div>
            <div class="muted">总分</div>
            <div class="score-total" :style="{ color: scoreColor(result.total_score) }">
              {{ result.total_score.toFixed(1) }}
            </div>
          </div>
          <el-tag :type="gradeType(result.grade)" size="large">{{ result.grade }} 级</el-tag>
        </div>
        <el-descriptions :column="2" size="small" border style="margin-top: 12px">
          <el-descriptions-item label="商品排面">{{ result.detection_count }}</el-descriptions-item>
          <el-descriptions-item label="耗时">{{ result.elapsed_ms.toFixed(0) }} ms</el-descriptions-item>
          <el-descriptions-item label="货架层数">{{ result.layer_count }}</el-descriptions-item>
          <el-descriptions-item label="后端">{{ result.backend }}</el-descriptions-item>
        </el-descriptions>
        <div class="dims">
          <div v-for="dim in dimensionList" :key="dim.key" class="dim">
            <span>{{ dim.label }}</span>
            <span :style="{ color: scoreColor(dim.score) }">{{ dim.score.toFixed(1) }}</span>
          </div>
        </div>
        <el-alert
          v-if="result.warnings.length"
          type="warning"
          :closable="false"
          show-icon
          style="margin-top: 12px"
        >
          <div v-for="(warning, index) in result.warnings" :key="index">{{ warning }}</div>
        </el-alert>
      </el-card>
    </el-col>

    <el-col :xs="24" :md="16">
      <el-card shadow="never">
        <template #header>
          <div class="card-header">
            <span>2. 检测结果</span>
            <span v-if="result" class="muted">record #{{ result.record_id }}</span>
          </div>
        </template>

        <el-empty v-if="!result" description="上传图片后点击「开始检测」，或直接用「演示图片」试跑" />

        <template v-else>
          <el-tabs v-model="activeTab">
            <el-tab-pane label="标注图" name="annotated">
              <el-image
                v-if="result.result_image_url"
                :src="result.result_image_url"
                fit="contain"
                style="width: 100%; max-height: 520px"
                :preview-src-list="[result.result_image_url]"
                preview-teleported
              />
            </el-tab-pane>
            <el-tab-pane label="原图" name="original">
              <el-image
                v-if="result.image_url"
                :src="result.image_url"
                fit="contain"
                style="width: 100%; max-height: 520px"
                :preview-src-list="[result.image_url]"
                preview-teleported
              />
            </el-tab-pane>
            <el-tab-pane label="排面明细" name="detail">
              <el-table :data="result.detections" size="small" height="430">
                <el-table-column prop="sku_id" label="SKU" width="100" />
                <el-table-column prop="sku_name" label="名称" show-overflow-tooltip />
                <el-table-column label="位置 / 尺寸" min-width="150">
                  <template #default="{ row }">x{{ row.x }} y{{ row.y }} · {{ row.w }}×{{ row.h }}</template>
                </el-table-column>
                <el-table-column label="相似度" width="100">
                  <template #default="{ row }">{{ row.score.toFixed(3) }}</template>
                </el-table-column>
                <el-table-column prop="layer" label="层" width="60" />
                <el-table-column prop="row" label="排" width="60" />
              </el-table>
            </el-tab-pane>
          </el-tabs>

          <el-divider content-position="left">SKU 排面汇总</el-divider>
          <el-table :data="result.sku_summary" size="small">
            <el-table-column prop="sku_id" label="SKU" width="110" />
            <el-table-column prop="sku_name" label="名称" show-overflow-tooltip />
            <el-table-column prop="count" label="排面数" width="90" align="right" />
            <el-table-column label="占比" width="110">
              <template #default="{ row }">{{ (row.share * 100).toFixed(1) }}%</template>
            </el-table-column>
            <el-table-column label="平均相似度" width="120">
              <template #default="{ row }">{{ row.mean_score.toFixed(3) }}</template>
            </el-table-column>
            <el-table-column label="所在层" width="110">
              <template #default="{ row }">{{ row.layers.join(', ') || '—' }}</template>
            </el-table-column>
          </el-table>

          <div class="downloads">
            <a :href="`/api/report/export/record/${result.record_id}?fmt=csv`" target="_blank">下载明细 CSV</a>
            <a :href="`/api/report/export/record/${result.record_id}?fmt=json`" target="_blank">下载 JSON</a>
          </div>
        </template>
      </el-card>
    </el-col>
  </el-row>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import type { UploadFile } from 'element-plus'
import { detectionApi, uploadApi } from '@/api'
import type { DetectionResult } from '@/api'

const running = ref(false)
const filePath = ref('')
const previewUrl = ref('')
const sourceName = ref('')
const threshold = ref(0.72)
const backend = ref('template')
const backends = ref<string[]>(['template'])
const result = ref<DetectionResult | null>(null)
const activeTab = ref('annotated')

const DIM_LABELS: Record<string, string> = {
  facing: '排面',
  stockout: '缺货',
  neatness: '整齐度',
  misplace: '错位',
}

const dimensionList = computed(() => {
  if (!result.value) return []
  return Object.entries(result.value.dimensions || {}).map(([key, dim]) => ({
    key,
    label: DIM_LABELS[key] || dim.label || key,
    score: Number(dim.score),
  }))
})

function backendLabel(name: string) {
  return name === 'template' ? 'template（离线模板匹配）' : 'onnx（YOLO 模型）'
}

function scoreColor(score: number) {
  if (score >= 90) return '#67C23A'
  if (score >= 75) return '#409EFF'
  if (score >= 60) return '#E6A23C'
  return '#F56C6C'
}

function gradeType(grade: string) {
  if (grade === 'A') return 'success'
  if (grade === 'B') return 'primary'
  if (grade === 'C') return 'warning'
  return 'danger'
}

async function onFileChange(file: UploadFile) {
  if (!file.raw) return
  try {
    const { data } = await uploadApi.uploadImage(file.raw)
    filePath.value = data.filepath
    previewUrl.value = data.url
    sourceName.value = `${data.filename} · ${data.width}×${data.height}`
    result.value = null
  } catch (error: any) {
    ElMessage.error(error?.response?.detail || error?.response?.data?.detail || '上传失败')
  }
}

async function run() {
  if (!filePath.value) return
  running.value = true
  try {
    const { data } = await detectionApi.run(filePath.value, threshold.value, backend.value)
    result.value = data
    previewUrl.value = data.image_url || previewUrl.value
    activeTab.value = 'annotated'
    ElMessage.success(`识别到 ${data.detection_count} 个排面，总分 ${data.total_score.toFixed(1)}`)
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '检测失败')
  } finally {
    running.value = false
  }
}

async function runDemo() {
  running.value = true
  try {
    const { data } = await detectionApi.demo()
    result.value = data
    filePath.value = ''
    previewUrl.value = data.image_url
    sourceName.value = '内置合成货架图（6 个 SKU，2×3）'
    activeTab.value = 'annotated'
    ElMessage.success(`演示图识别到 ${data.detection_count} 个排面`)
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '演示检测失败')
  } finally {
    running.value = false
  }
}

function reset() {
  filePath.value = ''
  previewUrl.value = ''
  sourceName.value = ''
  result.value = null
}

onMounted(async () => {
  try {
    const { data } = await detectionApi.backends()
    backends.value = data.backends.length ? data.backends : ['template']
    backend.value = data.default || 'template'
  } catch {
    /* keep defaults */
  }
})
</script>

<style scoped>
.preview { margin-top: 12px; }
.field { margin-bottom: 12px; }
.field-label { display: block; font-size: 13px; color: #606266; margin-bottom: 6px; }
.actions { display: flex; gap: 8px; margin-top: 8px; }
.score-head { display: flex; align-items: center; justify-content: space-between; }
.score-total { font-size: 34px; font-weight: 700; line-height: 1.1; }
.dims { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px 12px; margin-top: 12px; font-size: 13px; }
.dim { display: flex; align-items: center; justify-content: space-between; background: #f7f8fa; border-radius: 4px; padding: 6px 10px; }
.card-header { display: flex; align-items: center; justify-content: space-between; }
.downloads { margin-top: 12px; display: flex; gap: 16px; font-size: 13px; }
.downloads a { color: #409eff; text-decoration: none; }
.muted { color: #909399; font-size: 12px; }
</style>