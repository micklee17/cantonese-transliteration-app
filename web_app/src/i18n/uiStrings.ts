export type UiLocale = 'zh-Hans' | 'zh-Hant';

export const LOCALE_STORAGE_KEY = 'canton-dex.locale';

export interface UiStrings {
  appTitle: string;
  tabInput: string;
  tabScan: string;
  settings: string;
  close: string;
  language: string;
  langHans: string;
  langHant: string;
  theme: string;
  lightMode: string;
  darkMode: string;
  improveModel: string;
  fx: string;
  inputPlaceholder: string;
  clear: string;
  paste: string;
  history: string;
  clearHistory: string;
  spoken: string;
  spokenTip: string;
  speedSlow: string;
  speedNormal: string;
  speedFast: string;
  speak: string;
  stop: string;
  copy: string;
  copied: string;
  copyFailed: string;
  pasteManual: string;
  viewOriginal: string;
  viewList: string;
  zoomIn: string;
  zoomOut: string;
  uploadPhoto: string;
  photoBtn: string;
  retake: string;
  capture: string;
  enableOcr: string;
  ocrLoadFailed: string;
  ocrFailed: string;
  noCjkFound: string;
  readFailed: string;
  noCamera: string;
  noCameraHttps: string;
  showAllOverlay: string;
  tapOnlyOverlay: string;
  prevLine: string;
  nextLine: string;
  sendToInput: string;
  readAll: string;
  copyAll: string;
  loading: string;
  dinoTitle: string;
  dinoHint: string;
  dinoRestart: string;
  themes: {
    default: string;
    christmas: string;
    'lunar-new-year': string;
    'new-year': string;
    'mid-autumn': string;
    halloween: string;
  };
}

const ZH_HANS: UiStrings = {
  appTitle: '粤语注音 CANTON-DEX',
  tabInput: '输入',
  tabScan: '扫描',
  settings: '设置',
  close: '关闭',
  language: '界面语言',
  langHans: '简体',
  langHant: '繁體',
  theme: '主题',
  lightMode: '浅色模式',
  darkMode: '深色模式',
  improveModel: '改进模型',
  fx: '动效',
  inputPlaceholder: '输入中文',
  clear: '清除',
  paste: '粘贴',
  history: '历史记录',
  clearHistory: '清空',
  spoken: '口语',
  spokenTip: '切换粤语口语',
  speedSlow: '慢',
  speedNormal: '中',
  speedFast: '快',
  speak: '朗读',
  stop: '停止',
  copy: '复制',
  copied: '已复制',
  copyFailed: '复制失败',
  pasteManual: '请手动粘贴',
  viewOriginal: '原图',
  viewList: '清单',
  zoomIn: '放大',
  zoomOut: '缩小',
  uploadPhoto: '上传图片',
  photoBtn: '相册',
  retake: '重拍',
  capture: '拍照',
  enableOcr: '启用 OCR',
  ocrLoadFailed: 'OCR 加载失败',
  ocrFailed: '识别失败',
  noCjkFound: '未检测到中文',
  readFailed: '无法读取图片',
  noCamera: '无法打开相机，请上传图片',
  noCameraHttps: '请使用 HTTPS 或上传图片',
  showAllOverlay: '全部标音',
  tapOnlyOverlay: '点选模式',
  prevLine: '上一行',
  nextLine: '下一行',
  sendToInput: '送至输入',
  readAll: '朗读全部',
  copyAll: '复制全部',
  loading: '加载中...',
  dinoTitle: 'CANTON-DINO',
  dinoHint: '点击或按空格跳跃',
  dinoRestart: '再来一局',
  themes: {
    default: '默认',
    christmas: '圣诞',
    'lunar-new-year': '春节',
    'new-year': '元旦',
    'mid-autumn': '中秋',
    halloween: '万圣',
  },
};

const ZH_HANT: UiStrings = {
  appTitle: '粵語音譯 CANTON-DEX',
  tabInput: '輸入',
  tabScan: '掃描',
  settings: '設定',
  close: '關閉',
  language: '介面語言',
  langHans: '简体',
  langHant: '繁體',
  theme: '主題',
  lightMode: '淺色模式',
  darkMode: '深色模式',
  improveModel: '改進模型',
  fx: '動效',
  inputPlaceholder: '輸入中文',
  clear: '清除',
  paste: '貼上',
  history: '歷史紀錄',
  clearHistory: '清空',
  spoken: '口語',
  spokenTip: '切換粵語口語',
  speedSlow: '慢',
  speedNormal: '中',
  speedFast: '快',
  speak: '朗讀',
  stop: '停止',
  copy: '複製',
  copied: '已複製',
  copyFailed: '複製失敗',
  pasteManual: '請手動貼上',
  viewOriginal: '原圖',
  viewList: '清單',
  zoomIn: '放大',
  zoomOut: '縮小',
  uploadPhoto: '上傳圖片',
  photoBtn: '相簿',
  retake: '重拍',
  capture: '拍照',
  enableOcr: '啟用 OCR',
  ocrLoadFailed: 'OCR 載入失敗',
  ocrFailed: '辨識失敗',
  noCjkFound: '未偵測到中文',
  readFailed: '無法讀取圖片',
  noCamera: '無法開啟相機，請上傳圖片',
  noCameraHttps: '請使用 HTTPS 或上傳圖片',
  showAllOverlay: '全部標音',
  tapOnlyOverlay: '點選模式',
  prevLine: '上一行',
  nextLine: '下一行',
  sendToInput: '送至輸入',
  readAll: '朗讀全部',
  copyAll: '複製全部',
  loading: '載入中...',
  dinoTitle: 'CANTON-DINO',
  dinoHint: '點擊或按空白鍵跳躍',
  dinoRestart: '再來一局',
  themes: {
    default: '默認',
    christmas: '聖誕',
    'lunar-new-year': '新年',
    'new-year': '元旦',
    'mid-autumn': '中秋',
    halloween: '萬聖',
  },
};

export function getUiStrings(locale: UiLocale): UiStrings {
  return locale === 'zh-Hant' ? ZH_HANT : ZH_HANS;
}

export function readStoredLocale(): UiLocale {
  try {
    const v = localStorage.getItem(LOCALE_STORAGE_KEY);
    if (v === 'zh-Hant' || v === 'zh-Hans') return v;
  } catch {
    // ignore storage errors
  }
  return 'zh-Hans';
}

export function saveStoredLocale(locale: UiLocale): void {
  try {
    localStorage.setItem(LOCALE_STORAGE_KEY, locale);
  } catch {
    // ignore storage errors
  }
}
