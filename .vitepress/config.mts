import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitepress'
import { obsidianMarkdownPlugin } from './obsidianPlugin.mts'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT_DIR = path.resolve(__dirname, '..')

const architectureSidebar = [
  {
    text: '第一册 · LeRobot 架构书',
    link: '/architecture/',
  },
  {
    text: '第一卷 · 系统边界与核心契约',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/architecture/core/' },
      { text: '01 系统边界', link: '/architecture/core/system' },
      { text: '02 包依赖与装配', link: '/architecture/core/packages' },
      { text: '03 配置解析与实验装配', link: '/architecture/core/configuration' },
      { text: '04 一帧数据的五种表示', link: '/architecture/core/contracts' },
      { text: '05 特征契约', link: '/architecture/core/features' },
      { text: '06 处理器流水线', link: '/architecture/core/processors' },
      { text: '07 策略工厂', link: '/architecture/core/policies' },
    ],
  },
  {
    text: '第二卷 · 硬件抽象与数据采集',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/architecture/hardware/' },
      { text: '08 电机与相机', link: '/architecture/hardware/devices' },
      { text: '09 机器人与遥操作器', link: '/architecture/hardware/embodiment' },
      { text: '10 采集与回放', link: '/architecture/hardware/recording' },
    ],
  },
  {
    text: '第三卷 · 数据集存储、读取与标注',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/architecture/data/' },
      { text: '11 数据集 v3 存储', link: '/architecture/data/storage' },
      { text: '12 多模态时间窗读取', link: '/architecture/data/reading' },
      { text: '13 流式训练读取', link: '/architecture/data/streaming' },
      { text: '14 合并、划分与配方', link: '/architecture/data/mixtures' },
      { text: '15 语言与阶段标注', link: '/architecture/data/annotations' },
      { text: '16 消息、模板与监督', link: '/architecture/data/language' },
    ],
  },
  {
    text: '第四卷 · 训练、分布式与强化学习',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/architecture/training/' },
      { text: '17 训练循环', link: '/architecture/training/training' },
      { text: '18 数据并行与 FSDP2', link: '/architecture/training/distributed' },
      { text: '19 检查点与恢复', link: '/architecture/training/checkpoints' },
      { text: '20 奖励与离线评分架构', link: '/architecture/training/rewards' },
      { text: '21 在线强化学习架构', link: '/architecture/training/reinforcement' },
    ],
  },
  {
    text: '第五卷 · 仿真、部署与远端通信',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/architecture/runtime/' },
      { text: '22 仿真环境', link: '/architecture/runtime/simulation' },
      { text: '23 仿真评测', link: '/architecture/runtime/evaluation' },
      { text: '24 机器人部署', link: '/architecture/runtime/rollout' },
      { text: '25 推理引擎', link: '/architecture/runtime/inference' },
      { text: '26 远端策略服务', link: '/architecture/runtime/remote' },
      { text: '27 传输协议', link: '/architecture/runtime/transport' },
    ],
  },
  {
    text: '第六卷 · 运维、扩展与案例地图',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/architecture/operations/' },
      { text: '28 可观测性与遥测', link: '/architecture/operations/telemetry' },
      { text: '29 作业、性能与发布', link: '/architecture/operations/operations' },
      { text: '30 扩展点设计', link: '/architecture/operations/extensions' },
      { text: '31 跨模块故障追踪案例', link: '/architecture/operations/journeys' },
      { text: '32 源码地图', link: '/architecture/operations/atlas' },
    ],
  },
]

const algorithmsSidebar = [
  {
    text: '第二册 · LeRobot 算法书',
    link: '/algorithms/',
  },
  {
    text: '第一卷 · 算法底座',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/algorithms/foundations/' },
      { text: '01 训练目标与损失归约', link: '/algorithms/foundations/objectives' },
      { text: '02 动作轨迹的五种表示', link: '/algorithms/foundations/representations' },
      { text: '03 流匹配与连续生成', link: '/algorithms/foundations/flow' },
      { text: '04 多模态注意力与 KV 缓存', link: '/algorithms/foundations/attention' },
    ],
  },
  {
    text: '第二卷 · 模仿学习',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/algorithms/imitation/' },
      { text: '05 ACT', link: '/algorithms/imitation/act' },
      { text: '06 Diffusion Policy', link: '/algorithms/imitation/diffusion' },
      { text: '07 VQ-BeT', link: '/algorithms/imitation/vqbet' },
      { text: '08 Multi-Task DiT', link: '/algorithms/imitation/multitask' },
      { text: '09 DAgger 与人工纠错', link: '/algorithms/imitation/dagger' },
    ],
  },
  {
    text: '第三卷 · 视觉语言动作模型（VLA）',
    collapsed: false,
    items: [
      { text: '卷首导读与选型', link: '/algorithms/vla/' },
      { text: '10 π0 ★', link: '/algorithms/vla/pi0' },
      { text: '11 π0.5', link: '/algorithms/vla/pi05' },
      { text: '12 SmolVLA', link: '/algorithms/vla/smolvla' },
      { text: '13 Evo-1', link: '/algorithms/vla/evo1' },
      { text: '14 π0-FAST ★', link: '/algorithms/vla/fast' },
      { text: '15 NAT-VLA ★', link: '/algorithms/vla/nat' },
      { text: '16 WALL-X', link: '/algorithms/vla/wallx' },
      { text: '17 WALL-OSS 0.5', link: '/algorithms/vla/wall05' },
      { text: '18 GR00T N1.7 ★', link: '/algorithms/vla/groot' },
      { text: '19 X-VLA', link: '/algorithms/vla/xvla' },
      { text: '20 DM0.5', link: '/algorithms/vla/dm05' },
      { text: '21 LingBot-VLA 2.0', link: '/algorithms/vla/lingbot_vla2' },
      { text: '22 EO-1 ★', link: '/algorithms/vla/eo1' },
      { text: '23 FineART-VLA ★', link: '/algorithms/vla/fineart' },
      { text: '24 MolmoAct2', link: '/algorithms/vla/molmoact2' },
      { text: '25 OpenGalaxea G0.5', link: '/algorithms/vla/g05' },
    ],
  },
  {
    text: '第四卷 · 世界模型与视频动作模型',
    collapsed: false,
    items: [
      { text: '卷首导读与依赖分析', link: '/algorithms/world/' },
      { text: '26 VLA-JEPA', link: '/algorithms/world/jepa' },
      { text: '27 Fast-WAM 与 Faster-WAM', link: '/algorithms/world/fastwam' },
      { text: '28 LaWAM', link: '/algorithms/world/lawam' },
      { text: '29 Long-WAM', link: '/algorithms/world/longwam' },
      { text: '30 Cosmos 3 Nano 与 Edge', link: '/algorithms/world/cosmos' },
      { text: '31 FLUX.3 Action', link: '/algorithms/world/flux' },
      { text: '32 LingBot-VA', link: '/algorithms/world/lingbot_va' },
      { text: '33 Praxis-1', link: '/algorithms/world/praxis' },
    ],
  },
  {
    text: '第五卷 · 强化学习与潜空间规划',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/algorithms/rl/' },
      { text: '34 TD-MPC', link: '/algorithms/rl/tdmpc' },
      { text: '35 高斯策略与 SAC', link: '/algorithms/rl/sac' },
      { text: '36 经验回放', link: '/algorithms/rl/replay' },
      { text: '37 HIL-SERL', link: '/algorithms/rl/hil' },
    ],
  },
  {
    text: '第六卷 · 奖励建模与数据加权',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/algorithms/reward/' },
      { text: '38 奖励分类器', link: '/algorithms/reward/classifier' },
      { text: '39 SARM', link: '/algorithms/reward/sarm' },
      { text: '40 TOPReward', link: '/algorithms/reward/topreward' },
      { text: '41 RoboMeter', link: '/algorithms/reward/robometer' },
      { text: '42 RA-BC 样本加权', link: '/algorithms/reward/weighting' },
    ],
  },
  {
    text: '第七卷 · 数据、优化与微调',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/algorithms/training/' },
      { text: '43 采样概率与梯度', link: '/algorithms/training/sampling' },
      { text: '44 统计量与归一化', link: '/algorithms/training/normalization' },
      { text: '45 视觉输入的数值语义', link: '/algorithms/training/imaging' },
      { text: '46 动作参考系', link: '/algorithms/training/actions' },
      { text: '47 优化与精度', link: '/algorithms/training/optimization' },
      { text: '48 冻结与适配', link: '/algorithms/training/adaptation' },
    ],
  },
  {
    text: '第八卷 · 推理调度与真机控制',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/algorithms/control/' },
      { text: '49 实时动作分块（RTC）', link: '/algorithms/control/rtc' },
      { text: '50 动作调度', link: '/algorithms/control/scheduling' },
      { text: '51 分层控制', link: '/algorithms/control/planning' },
      { text: '52 运动学与旋转', link: '/algorithms/control/kinematics' },
      { text: '53 真机控制', link: '/algorithms/control/control' },
    ],
  },
  {
    text: '第九卷 · 实验设计与评测',
    collapsed: false,
    items: [
      { text: '卷首导读', link: '/algorithms/evaluation/' },
      { text: '54 可控策略比较与实验设计', link: '/algorithms/evaluation/research' },
      { text: '55 评测指标与统计检验', link: '/algorithms/evaluation/metrics' },
    ],
  },
  {
    text: '附录 · 演进时间线',
    collapsed: false,
    items: [
      { text: '附录目录', link: '/algorithms/appendix/' },
      { text: '56 研究与工程演进双时间线', link: '/algorithms/appendix/timeline' },
    ],
  },
]

const notesSidebar = [
  {
    text: '扩展笔记 · Notes',
    collapsed: false,
    items: [
      { text: '笔记索引与说明', link: '/notes/' },
      { text: 'CV 工程师的具身智能算法入门路径', link: '/notes/cv-to-embodied' },
      { text: '从动作块到 VLA 强化微调：沿四篇论文读 LeRobot', link: '/notes/from-diffusion-policy-to-conrft' },
    ],
  },
  {
    text: '返回正式书册',
    collapsed: false,
    items: [
      { text: '学习书架', link: '/' },
      { text: '第一册 · LeRobot 架构书', link: '/architecture/' },
      { text: '第二册 · LeRobot 算法书', link: '/algorithms/' },
    ],
  },
]

const rootSidebar = [
  {
    text: '开始阅读',
    items: [
      { text: '学习书架', link: '/' },
      { text: '入门导论：从数据到真机部署', link: '/overview' },
    ],
  },
  {
    text: '两册直达',
    items: [
      { text: '第一册 · LeRobot 架构书（6 卷 32 章）', link: '/architecture/' },
      { text: '第二册 · LeRobot 算法书（9 卷与附录 56 章）', link: '/algorithms/' },
      { text: '源码地图（按目录与注册名查实现）', link: '/architecture/operations/atlas' },
      { text: '研究与工程演进双时间线', link: '/algorithms/appendix/timeline' },
    ],
  },
  {
    text: '扩展笔记（独立于正式书册）',
    items: [
      { text: '笔记索引与说明', link: '/notes/' },
      { text: 'CV 工程师的具身智能算法入门路径', link: '/notes/cv-to-embodied' },
      { text: '从动作块到 VLA 强化微调：沿四篇论文读 LeRobot', link: '/notes/from-diffusion-policy-to-conrft' },
    ],
  },
]

export default defineConfig({
  lang: 'zh-CN',
  title: 'LeRobot 源码与算法书',
  description: '基于 LeRobot 0.7.2 的系统架构与具身机器人学习算法专著',
  base: process.env.VITEPRESS_BASE || '/',
  cleanUrls: true,
  lastUpdated: false,
  srcExclude: ['.agents/**', 'README.md'],

  markdown: {
    math: true,
    config(md) {
      const defaultFence = md.renderer.rules.fence
      md.renderer.rules.fence = (tokens, idx, options, env, self) => {
        const token = tokens[idx]
        if (token.info.trim().toLowerCase() === 'mermaid') {
          const encoded = encodeURIComponent(token.content)
          return `<Mermaid code="${encoded}" />\n`
        }
        return defaultFence
          ? defaultFence(tokens, idx, options, env, self)
          : self.renderToken(tokens, idx, options)
      }
    },
  },

  vite: {
    plugins: [obsidianMarkdownPlugin(ROOT_DIR)],
  },

  themeConfig: {
    siteTitle: 'LeRobot 学习书架',
    nav: [
      { text: '书架', link: '/' },
      { text: '入门导论', link: '/overview' },
      { text: '架构书', link: '/architecture/', activeMatch: '^/architecture/' },
      { text: '算法书', link: '/algorithms/', activeMatch: '^/algorithms/' },
      { text: '源码地图', link: '/architecture/operations/atlas' },
      { text: '时间线', link: '/algorithms/appendix/timeline' },
      { text: '扩展笔记', link: '/notes/', activeMatch: '^/notes/' },
    ],
    sidebar: {
      '/architecture/': architectureSidebar,
      '/algorithms/': algorithmsSidebar,
      '/notes/': notesSidebar,
      '/': rootSidebar,
    },
    outline: {
      level: [2, 3],
      label: '本页目录',
    },
    docFooter: {
      prev: '上一章',
      next: '下一章',
    },
    darkModeSwitchLabel: '外观',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',
    sidebarMenuLabel: '目录',
    returnToTopLabel: '回到顶部',
    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索全书', buttonAriaLabel: '搜索全书' },
          modal: {
            noResultsText: '未找到相关内容',
            resetButtonTitle: '清除查询条件',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' },
          },
        },
      },
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/huggingface/lerobot' },
    ],
  },
})
