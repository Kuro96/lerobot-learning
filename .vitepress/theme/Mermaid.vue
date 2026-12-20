<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'

const props = defineProps<{ code: string }>()
const { isDark } = useData()
const svg = ref('')
const error = ref('')
let renderSeq = 0

async function renderDiagram() {
  const seq = ++renderSeq
  try {
    const mermaid = (await import('mermaid')).default
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      theme: isDark.value ? 'dark' : 'default',
      flowchart: { useMaxWidth: true, htmlLabels: true },
      sequence: { useMaxWidth: true },
    })
    const source = decodeURIComponent(props.code)
    const id = `mermaid-${Math.random().toString(36).slice(2, 10)}-${seq}`
    const rendered = await mermaid.render(id, source)
    if (seq === renderSeq) {
      svg.value = rendered.svg
      error.value = ''
    }
  } catch (err) {
    if (seq === renderSeq) {
      error.value = err instanceof Error ? err.message : String(err)
    }
  }
}

onMounted(renderDiagram)
watch(isDark, renderDiagram)
</script>

<template>
  <div class="vp-mermaid-wrap">
    <div v-if="svg" class="vp-mermaid-svg" v-html="svg" />
    <pre v-else-if="error" class="vp-mermaid-error">{{ error }}</pre>
    <div v-else class="vp-mermaid-loading">图表加载中…</div>
  </div>
</template>
