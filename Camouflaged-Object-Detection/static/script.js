const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const errorEl = document.getElementById('error');

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.style.display = 'block';
  results.style.display = 'none';
}

function hideError() {
  errorEl.style.display = 'none';
}

function showLoading() {
  loading.style.display = 'block';
  results.style.display = 'none';
  hideError();
}

function hideLoading() {
  loading.style.display = 'none';
}

function showResults(detections) {
  const grid = document.getElementById('resultsGrid');
  grid.innerHTML = '';
  detections.forEach((src) => {
    const img = document.createElement('img');
    img.src = src;
    img.alt = 'Detection';
    img.className = 'result-img';
    grid.appendChild(img);
  });
  results.style.display = 'block';
  hideLoading();
}

function readAsDataURL(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function apiUrl(path) {
  return (window.location.origin || '') + path;
}

async function processFiles(files) {
  const imageFiles = Array.from(files).filter(f => f.type.startsWith('image/'));
  if (imageFiles.length === 0) {
    showError('Please select image files (jpg, png, etc.)');
    return;
  }

  showLoading();
  try {
    const base64List = await Promise.all(imageFiles.map(readAsDataURL));
    let res = await fetch(apiUrl('/api/detect-batch'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ images: base64List }),
    });

    if (res.status === 404) {
      const detections = [];
      for (const base64 of base64List) {
        const r = await fetch(apiUrl('/api/detect'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: base64 }),
        });
        if (r.ok) {
          const d = await r.json();
          if (d.detection) detections.push(d.detection);
        }
      }
      if (detections.length === 0) throw new Error('Detection failed');
      showResults(detections);
      return;
    }

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      const msg = err.detail || err.message || 'Detection failed';
      throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    }

    const data = await res.json();
    const valid = (data.detections || []).filter(Boolean);
    if (valid.length === 0) {
      showError('No images could be processed');
      return;
    }
    showResults(valid);
  } catch (e) {
    hideLoading();
    showError(e.message || 'Something went wrong');
  }
}

dropZone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
  const files = e.target.files;
  if (files?.length) processFiles(files);
  fileInput.value = '';
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  const files = e.dataTransfer.files;
  if (files?.length) processFiles(files);
});

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('dragover');
});
