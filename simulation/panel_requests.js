/* Bounded local requests. Polling never queues another request for the same URL. */
const panelPendingReads = new Map();
async function panelRequestOnce(url, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), url.startsWith('/api/operations/') ? 90000 : 20000);
  try {
    const response = await fetch(url, {...options, signal: controller.signal});
    // Include reading the body in the deadline, not just receipt of HTTP headers.
    const body = await response.text();
    return new Response(body, {status: response.status, statusText: response.statusText, headers: response.headers});
  } catch (error) {
    if (error.name === 'AbortError') {
      throw Error('The control panel did not respond in time. Training may still be running. Refresh status before retrying a command.');
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}
async function panelFetch(url, options = {}) {
  if ((options.method || 'GET').toUpperCase() !== 'GET') return panelRequestOnce(url, options);
  if (!panelPendingReads.has(url)) {
    const pending = panelRequestOnce(url, options).finally(() => panelPendingReads.delete(url));
    panelPendingReads.set(url, pending);
  }
  return (await panelPendingReads.get(url)).clone();
}
