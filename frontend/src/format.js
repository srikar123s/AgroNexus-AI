const dateFormat = new Intl.DateTimeFormat('en-IN', {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC',
})

export function formatDate(value) {
  return dateFormat.format(new Date(value))
}

export function formatCropName(value) {
  if (!value) return ''
  return String(value)
    .replace(/\s*&\s*/g, ' & ')
    .replace(/\s*\(\s*/g, ' (')
    .replace(/\s*\)\s*/g, ') ')
    .replace(/\s+/g, ' ')
    .trim()
}
