const dateFormat = new Intl.DateTimeFormat('en-IN', {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC',
})

export function formatDate(value) {
  return dateFormat.format(new Date(value))
}
