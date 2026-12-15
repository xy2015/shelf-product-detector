<template>
  <div v-loading="loading">
    <el-row :gutter="16">
      <el-col :xs="12" :sm="12" :md="6" v-for="card in cards" :key="card.label">
        <el-card shadow="hover">
          <div class="metric-label">{{ card.label }}</div>
          <div class="metric-value">{{ card.value }}<span class="metric-unit">{{ card.unit }}</span></div>
          <div class="muted">{{ card.hint }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-row :gutter="16" style="margin-top: 16px">
      <el-col :xs="24" :md="14">
        <el-card shadow="never">
          <template #header>
            <div class="card-header">
              <span>陈列四维得分</span>
              <span class="muted">最近一次检测的明细见「检测记录」</span>
            </div>
          </template>
          <div v-for="dim in dimensions" :key="dim.key" class="dim-row">
            <span class="dim-name">{{ dim.label }}</span>
            <el-progress
              :percentage="Math.round(dim.score)"
              :stroke-width="12"
              :color="scoreColor(dim.score)"
              style="flex: 1"
            />
            <span class="dim-score">{{ dim.score.toFixed(1) }}</span>
          </div>
          <el-empty v-if="!dimensions.length" description="还没有检测数据" :image-size="70" />
        </el-card>
      </el-col>
      <el-col :xs="24" :md="10">
        <el-card shadow="never">
          <template #header>
            <div class="card-header">
              <span>SKU 排面排行</span>
              <span class="muted">最近 50 次检测累计</span>
            </div>
          </template>
          <el-table :data="stats.top_skus" size="small" :show-header="true" height="260">
            <el-table-column prop="sku_id" label="SKU" width="100" />
            <el-table-column prop="sku_name" label="名称" show-overflow-tooltip />
            <el-table-column prop="count" label="排面" width="70" align="right" />
          </el-table>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" style="margin-top: 16px">
      <template #header>
        <div class="card-header">
          <span>最近检测</span>
          <el-button type="primary" link @click="$router.push('/history')">查看全部</el-button>
        </div>
      </template>
      <el-table :data="records" size="small">
        <el-table-column label="结果图" width="110">
          <template #default="{ row }">
            <el-image
              v-if="row.result_image_url"
              :src="row.result_image_url"
              fit="cover"
              style="width: 84px; height: 56px; border-radius: 4px"
              :preview-src-list="[row.result_image_url]"
              preview-teleported
            />
            <span v-else class="muted">—</span>
          </template>
        </el-table-column>
        <el-table-column prop="id" label="#" width="70" />
        <el-table-column label="总分" width="110">
          <template #default="{ row }">
            <span :style="{ color: scoreColor(row.total_score), fontWeight: 600 }">
              {{ row.total_score.toFixed(1) }}
            </span>
          </template>
        </el-table-column>
        <el-table-column label="等级" width="80">
          <template #default="{ row }">
            <el-tag :type="gradeType(row.grade)" size="small">{{ row.grade }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="detection_count" label="商品数" width="90" align="right" />
        <el-table-column prop="backend" label="后端" width="100" />
        <el-table-column label="检测时间" min-width="160">
          <template #default="{ row }">{{ formatTime(row.created_at) }}</template>
        </el-table-column>
        <el-table-column label="操作" width="100">
          <template #default="{ row }">
            <el-button link type="primary" @click="$router.push({ path: '/history', query: { id: row.id } })">
              详情
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-empty v-if="!records.length" description="还没有检测记录，先去「商品检测」跑一张" :image-size="70" />
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { reportApi, detectionApi } from '@/api'
import type { DetectionRecord, Statistics } from '@/api'

const loading = ref(false)
const stats = ref<Statistics>({
  total_detections: 0,
  today_detections: 0,
  avg_total_score: 0,
  avg_scores: {},
  grade_buckets: {},
  avg_detection_count: 0,
  sku_count: 0,
  top_skus: [],
  trend: [],
  backends: [],
  default_backend: 'template',
})
const records = ref<DetectionRecord[]>([])

const cards = computed(() => [
  { label: '累计检测', value: stats.value.total_detections, unit: ' 次', hint: `今日 ${stats.value.today_detections} 次` },
  { label: '平均总分', value: stats.value.avg_total_score.toFixed(1), unit: ' 分', hint: '满分 100' },
  { label: '平均商品数', value: stats.value.avg_detection_count.toFixed(1), unit: ' 个', hint: '每张图片识别到的排面' },
  { label: 'SKU 数量', value: stats.value.sku_count, unit: ' 个', hint: '参考库中的商品' },
])

const DIM_LABELS: Record<string, string> = {
  facing: '排面（facing）',
  stockout: '缺货（stockout）',
  neatness: '整齐度（neatness）',
  misplace: '错位（misplace）',
}

const dimensions = computed(() =>
  Object.entries(stats.value.avg_scores || {}).map(([key, score]) => ({
    key,
    label: DIM_LABELS[key] || key,
    score: Number(score),
  }))
)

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

function formatTime(value: string) {
  return value ? value.replace('T', ' ').slice(0, 19) : ''
}

async function load() {
  loading.value = true
  try {
    const [statRes, recordRes] = await Promise.all([
      reportApi.statistics(),
      detectionApi.history(0, 8),
    ])
    stats.value = statRes.data
    records.value = recordRes.data
  } finally {
    loading.value = false
  }
}

onMounted(load)
</script>

<style scoped>
.metric-label { font-size: 13px; color: #909399; }
.metric-value { font-size: 30px; font-weight: 600; color: #303133; margin: 6px 0 2px; }
.metric-unit { font-size: 14px; color: #909399; font-weight: 400; }
.card-header { display: flex; align-items: center; justify-content: space-between; }
.dim-row { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
.dim-name { width: 150px; font-size: 13px; color: #606266; }
.dim-score { width: 46px; text-align: right; font-size: 13px; color: #303133; }
.muted { color: #909399; font-size: 12px; }
</style>