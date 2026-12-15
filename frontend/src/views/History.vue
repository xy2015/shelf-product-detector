<template>
  <el-card shadow="never">
    <template #header>
      <div class="card-header">
        <span>检测记录</span>
        <div class="tools">
          <el-button size="small" @click="load">刷新</el-button>
          <a :href="reportApi.exportRecordsUrl()" target="_blank">
            <el-button size="small" type="primary" plain>导出 CSV</el-button>
          </a>
        </div>
      </div>
    </template>

    <el-table :data="records" v-loading="loading" size="small">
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
      <el-table-column label="总分" width="100">
        <template #default="{ row }">
          <span :style="{ color: scoreColor(row.total_score), fontWeight: 600 }">{{ row.total_score.toFixed(1) }}</span>
        </template>
      </el-table-column>
      <el-table-column label="等级" width="80">
        <template #default="{ row }">
          <el-tag size="small" :type="gradeType(row.grade)">{{ row.grade }}</el-tag>
        </template>
      </el-table-column>
      <el-table-column label="排面 / 缺货 / 整齐 / 错位" min-width="230">
        <template #default="{ row }">
          <span class="muted">
            {{ row.scores.facing?.toFixed(0) }} / {{ row.scores.stockout?.toFixed(0) }} /
            {{ row.scores.neatness?.toFixed(0) }} / {{ row.scores.misplace?.toFixed(0) }}
          </span>
        </template>
      </el-table-column>
      <el-table-column prop="detection_count" label="商品数" width="90" align="right" />
      <el-table-column prop="backend" label="后端" width="100" />
      <el-table-column label="耗时" width="90" align="right">
        <template #default="{ row }">{{ row.elapsed_ms.toFixed(0) }} ms</template>
      </el-table-column>
      <el-table-column label="时间" width="170">
        <template #default="{ row }">{{ formatTime(row.created_at) }}</template>
      </el-table-column>
      <el-table-column label="操作" width="170" fixed="right">
        <template #default="{ row }">
          <el-button link type="primary" @click="open(row.id)">详情</el-button>
          <el-button link type="danger" @click="remove(row.id)">删除</el-button>
        </template>
      </el-table-column>
    </el-table>

    <el-pagination
      style="margin-top: 12px; justify-content: flex-end"
      layout="total, prev, pager, next"
      :total="total"
      :page-size="pageSize"
      :current-page="page"
      @current-change="onPage"
    />
  </el-card>

  <el-dialog v-model="dialogVisible" title="检测详情" width="900px">
    <div v-if="detail" v-loading="detailLoading">
      <el-row :gutter="16">
        <el-col :span="12">
          <el-image
            v-if="detail.result_image_url"
            :src="detail.result_image_url"
            fit="contain"
            style="width: 100%; max-height: 340px; background: #f7f8fa"
            :preview-src-list="[detail.result_image_url]"
            preview-teleported
          />
        </el-col>
        <el-col :span="12">
          <el-descriptions :column="2" size="small" border>
            <el-descriptions-item label="记录号">{{ detail.id }}</el-descriptions-item>
            <el-descriptions-item label="等级">{{ detail.grade }}</el-descriptions-item>
            <el-descriptions-item label="总分">{{ detail.total_score }}</el-descriptions-item>
            <el-descriptions-item label="后端">{{ detail.backend }}</el-descriptions-item>
            <el-descriptions-item label="阈值">{{ detail.threshold }}</el-descriptions-item>
            <el-descriptions-item label="商品数">{{ detail.detection_count }}</el-descriptions-item>
            <el-descriptions-item label="耗时">{{ detail.elapsed_ms?.toFixed(0) }} ms</el-descriptions-item>
            <el-descriptions-item label="时间">{{ formatTime(detail.created_at || '') }}</el-descriptions-item>
          </el-descriptions>

          <el-divider content-position="left">四维得分</el-divider>
          <div v-for="(value, key) in detail.scores" :key="key" class="dim-row">
            <span class="dim-name">{{ DIM_LABELS[key] || key }}</span>
            <el-progress :percentage="Math.round(Number(value))" :stroke-width="10" :color="scoreColor(Number(value))" style="flex: 1" />
            <span class="dim-score">{{ Number(value).toFixed(1) }}</span>
          </div>

          <el-alert
            v-for="(dim, key) in detail.detail?.dimensions || {}"
            :key="key"
            v-show="dim.issue_count"
            type="warning"
            :closable="false"
            show-icon
            style="margin-top: 8px"
          >
            {{ dim.label }}：{{ dim.issue_count }} 项待处理
          </el-alert>
        </el-col>
      </el-row>

      <el-divider content-position="left">SKU 排面</el-divider>
      <el-table :data="detail.detail?.summary || []" size="small" max-height="240">
        <el-table-column prop="sku_id" label="SKU" width="110" />
        <el-table-column prop="sku_name" label="名称" show-overflow-tooltip />
        <el-table-column prop="count" label="排面" width="80" align="right" />
        <el-table-column label="占比" width="100">
          <template #default="{ row }">{{ (row.share * 100).toFixed(1) }}%</template>
        </el-table-column>
        <el-table-column label="平均相似度" width="120">
          <template #default="{ row }">{{ row.mean_score.toFixed(3) }}</template>
        </el-table-column>
      </el-table>

      <div class="downloads">
        <a :href="reportApi.exportRecordUrl(detail.id, 'csv')" target="_blank">下载明细 CSV</a>
        <a :href="reportApi.exportRecordUrl(detail.id, 'json')" target="_blank">下载 JSON</a>
      </div>
    </div>
  </el-dialog>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { detectionApi, reportApi } from '@/api'
import type { DetectionRecord } from '@/api'

const DIM_LABELS: Record<string, string> = {
  facing: '排面',
  stockout: '缺货',
  neatness: '整齐度',
  misplace: '错位',
}

const route = useRoute()
const records = ref<DetectionRecord[]>([])
const loading = ref(false)
const page = ref(1)
const pageSize = 20
const total = ref(0)
const dialogVisible = ref(false)
const detailLoading = ref(false)
const detail = ref<any>(null)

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
    const { data } = await detectionApi.history((page.value - 1) * pageSize, pageSize)
    records.value = data
    total.value = (page.value - 1) * pageSize + data.length + (data.length === pageSize ? 1 : 0)
  } finally {
    loading.value = false
  }
}

function onPage(value: number) {
  page.value = value
  load()
}

async function open(recordId: number) {
  dialogVisible.value = true
  detailLoading.value = true
  detail.value = null
  try {
    const { data } = await detectionApi.record(recordId)
    detail.value = data
  } catch {
    ElMessage.error('记录读取失败')
  } finally {
    detailLoading.value = false
  }
}

async function remove(recordId: number) {
  try {
    await ElMessageBox.confirm(`确定删除记录 #${recordId}？`, '删除确认', { type: 'warning' })
  } catch {
    return
  }
  await detectionApi.remove(recordId)
  ElMessage.success('已删除')
  load()
}

onMounted(() => {
  load()
  const id = Number(route.query.id)
  if (id) open(id)
})
</script>

<style scoped>
.card-header { display: flex; align-items: center; justify-content: space-between; }
.tools { display: flex; gap: 8px; align-items: center; }
.dim-row { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
.dim-name { width: 80px; font-size: 13px; color: #606266; }
.dim-score { width: 44px; text-align: right; font-size: 13px; }
.downloads { margin-top: 12px; display: flex; gap: 16px; font-size: 13px; }
.downloads a { color: #409eff; text-decoration: none; }
.muted { color: #909399; font-size: 12px; }
</style>