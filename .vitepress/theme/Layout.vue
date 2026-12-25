<script setup lang="ts">
import { computed } from 'vue'
import DefaultTheme from 'vitepress/theme'
import { useRoute } from 'vitepress'

const { Layout } = DefaultTheme
const route = useRoute()

const isNotesPage = computed(() => /(^|\/)notes(\/|$)/.test(route.path))
</script>

<template>
  <div :class="['vp-layout-shell', { 'vp-notes-section': isNotesPage }]">
    <Layout>
      <template #doc-before>
        <div
          v-if="isNotesPage"
          class="vp-notes-banner"
          role="note"
          aria-label="扩展笔记标识"
        >
          <span class="vp-notes-badge">NOTES · 扩展笔记</span>
          <span class="vp-notes-desc">独立专题笔记与论文精读，与两册正式专著分列管理</span>
        </div>
      </template>
    </Layout>
  </div>
</template>
