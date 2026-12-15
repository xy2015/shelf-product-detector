<template>
  <el-card shadow="never">
    <template #header>
      <div class="card-header">
        <span>SKU 参考库</span>
        <div class="tools">
          <el-button size="small" :loading="validating" @click="validate">校验参考图</el-button>
          <el-button size="small" @click="seedDemo">生成演示库</el-button>
          <el-button size="small" type="primary" @click="openCreate">新增 SKU</el-button>
        </div>
      </div>
    </template>

    <el-alert
      v-if="problems.length"
      type="warning"
      :closable="true"
      show-icon
      title="SKU 库存在问题"
      style="margin-bottom: 12px"
      @close="problems = []"
    >
      <div v-for="(problem, index) in problems" :key="index">{{ problem }}</div>
    </el-alert>

    <el-table :data="skus" v-loading="loading" size="small">
      <el-table-column label="参考图" width="90">
        <template #default="{ row }">
          <el-image
            v-if="row.reference_url"
            :src="row.reference_url"
            fit="contain"
            style="width: 56px; height: 56px; background: #f7f8fa; border-radius: 4px"
            :preview-src-list="[row.reference_url]"
            preview-teleported
          />
        </template>
      </el-table-column>
      <el-table-column prop="sku_id" label="SKU" width="130" />
      <el-table-column prop="name" label="名称" show-overflow-tooltip />
      <el-table-column prop="category" label="类别" width="110" />
      <el-table-column prop="brand" label="品牌" width="110" />
      <el-table-column label="阈值" width="90" align="right">
        <template #default="{ row }">{{ row.threshold.toFixed(2) }}</template>
      </el-table-column>
      <el-table-column label="宽高比" width="90" align="right">
        <template #default="{ row }">{{ row.expected_aspect_ratio?.toFixed(3) ?? '—' }}</template>
      </el-table-column>
      <el-table-column label="操作" width="220" fixed="right">
        <template #default="{ row }">
          <el-button link type="primary" @click="openEdit(row)">编辑</el-button>
          <el-button link type="primary" @click="replaceReference(row)">换参考图</el-button>
          <el-button link type="danger" @click="remove(row)">删除</el-button>
        </template>
      </el-table-column>
    </el-table>
    <el-empty v-if="!loading && !skus.length" description="SKU 库为空，点击「生成演示库」快速开始" :image-size="80" />
  </el-card>

  <el-dialog v-model="dialogVisible" :title="editing ? '编辑 SKU' : '新增 SKU'" width="520px">
    <el-form :model="form" label-width="90px">
      <el-form-item label="SKU 编码">
        <el-input v-model="form.sku_id" :disabled="editing" placeholder="例如 CM34108" />
      </el-form-item>
      <el-form-item label="名称">
        <el-input v-model="form.name" placeholder="商品名称" />
      </el-form-item>
      <el-form-item label="类别">
        <el-input v-model="form.category" placeholder="饮料 / 零食 …" />
      </el-form-item>
      <el-form-item label="品牌">
        <el-input v-model="form.brand" />
      </el-form-item>
      <el-form-item label="相似度阈值">
        <el-slider v-model="form.threshold" :min="0.4" :max="0.95" :step="0.01" show-input :show-input-controls="false" />
      </el-form-item>
      <el-form-item v-if="!editing" label="参考图">
        <div class="reference-box">
          <el-upload :auto-upload="false" :show-file-list="false" :on-change="onReferenceChange" accept=".jpg,.jpeg,.png,.bmp,.webp">
            <el-button size="small">选择正视图</el-button>
          </el-upload>
          <span class="muted">{{ form.reference_image || '未选择' }}</span>
        </div>
      </el-form-item>
    </el-form>
    <template #footer>
      <el-button @click="dialogVisible = false">取消</el-button>
      <el-button type="primary" :loading="saving" @click="save">保存</el-button>
    </template>
  </el-dialog>
</template>

<script setup lang="ts">
import { onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { UploadFile } from 'element-plus'
import { skusApi } from '@/api'
import type { Sku } from '@/api'

const skus = ref<Sku[]>([])
const loading = ref(false)
const validating = ref(false)
const saving = ref(false)
const problems = ref<string[]>([])
const dialogVisible = ref(false)
const editing = ref(false)

const form = reactive({
  sku_id: '',
  name: '',
  category: '',
  brand: '',
  threshold: 0.72,
  reference_image: '',
})

function resetForm() {
  form.sku_id = ''
  form.name = ''
  form.category = ''
  form.brand = ''
  form.threshold = 0.72
  form.reference_image = ''
}

async function load() {
  loading.value = true
  try {
    const { data } = await skusApi.list()
    skus.value = data
  } finally {
    loading.value = false
  }
}

function openCreate() {
  editing.value = false
  resetForm()
  dialogVisible.value = true
}

function openEdit(row: Sku) {
  editing.value = true
  form.sku_id = row.sku_id
  form.name = row.name
  form.category = row.category
  form.brand = row.brand
  form.threshold = row.threshold
  form.reference_image = row.reference_image
  dialogVisible.value = true
}

async function onReferenceChange(file: UploadFile) {
  if (!file.raw) return
  try {
    const { data } = await skusApi.uploadReference(file.raw)
    form.reference_image = data.reference_image
    ElMessage.success('参考图已上传')
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '参考图上传失败')
  }
}

async function save() {
  if (!form.sku_id.trim() || !form.name.trim()) {
    ElMessage.warning('请填写 SKU 编码与名称')
    return
  }
  saving.value = true
  try {
    if (editing.value) {
      await skusApi.update(form.sku_id, {
        name: form.name,
        category: form.category,
        brand: form.brand,
        threshold: form.threshold,
      })
    } else {
      if (!form.reference_image) {
        ElMessage.warning('请先选择参考图')
        saving.value = false
        return
      }
      await skusApi.create({ ...form })
    }
    ElMessage.success('已保存')
    dialogVisible.value = false
    load()
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '保存失败')
  } finally {
    saving.value = false
  }
}

async function replaceReference(row: Sku) {
  const input = document.createElement('input')
  input.type = 'file'
  input.accept = '.jpg,.jpeg,.png,.bmp,.webp'
  input.onchange = async () => {
    const file = input.files?.[0]
    if (!file) return
    try {
      await skusApi.replaceReference(row.sku_id, file)
      ElMessage.success('参考图已更新')
      load()
    } catch (error: any) {
      ElMessage.error(error?.response?.data?.detail || '更新失败')
    }
  }
  input.click()
}

async function remove(row: Sku) {
  try {
    await ElMessageBox.confirm(`删除 SKU ${row.sku_id}？历史检测记录不会受影响。`, '删除确认', { type: 'warning' })
  } catch {
    return
  }
  await skusApi.remove(row.sku_id)
  ElMessage.success('已删除')
  load()
}

async function validate() {
  validating.value = true
  try {
    const { data } = await skusApi.validate()
    problems.value = data.problems
    ElMessage[data.ok ? 'success' : 'warning'](data.ok ? 'SKU 库校验通过' : '发现问题，见上方提示')
  } finally {
    validating.value = false
  }
}

async function seedDemo() {
  try {
    await ElMessageBox.confirm('将重建 6 个合成演示 SKU（覆盖同名 SKU）并生成演示货架图。', '生成演示库', {
      type: 'info',
    })
  } catch {
    return
  }
  await skusApi.seedDemo()
  ElMessage.success('演示库已生成')
  load()
}

onMounted(load)
</script>

<style scoped>
.card-header { display: flex; align-items: center; justify-content: space-between; }
.tools { display: flex; gap: 8px; }
.reference-box { display: flex; align-items: center; gap: 12px; }
.muted { color: #909399; font-size: 12px; }
</style>