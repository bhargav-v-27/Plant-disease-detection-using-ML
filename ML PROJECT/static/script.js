document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.querySelector('.drop-zone');
    const fileInput = document.getElementById('file-input');
    const form = document.getElementById('upload-form');

    const loadingContainer = document.getElementById('loading-container');
    const resultSection = document.getElementById('result-section');
    const imagePreview = document.getElementById('image-preview');

    const predictionValue = document.getElementById('prediction-value');
    const confidenceBar = document.getElementById('confidence-bar');
    const confidenceTextVal = document.getElementById('confidence-text-val');

    // Setup drag and drop events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', handleDrop, false);

    // Setup click event for the whole dropzone
    dropZone.addEventListener('click', () => {
        fileInput.click();
    });

    // Handle file selection from dialog
    fileInput.addEventListener('change', function () {
        if (this.files.length > 0) {
            handleFile(this.files[0]);
        }
    });

    // Handle dropped file
    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;

        if (files.length > 0) {
            fileInput.files = files; // Sync with file input
            handleFile(files[0]);
        }
    }

    function handleFile(file) {
        if (!file.type.match('image.*')) {
            alert("Please upload a valid image file (jpg, png).");
            return;
        }

        // 1. Show preview image instantly
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;

            // Hide the upload form
            form.style.display = 'none';
            // Ensure result section is hidden
            resultSection.style.display = 'none';
            // reset bar
            confidenceBar.style.width = '0%';

            // Show loading shimmer
            loadingContainer.style.display = 'flex';

            // 2. Upload to server
            uploadFile(file);
        };
        reader.readAsDataURL(file);
    }

    async function uploadFile(file) {
        const formData = new FormData();
        formData.append('file', file);

        try {
            // POST to the Flask web server
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`Server returned status: ${response.status}`);
            }

            const data = await response.json();

            if (data.error) {
                throw new Error(data.error);
            }

            // Fake a slight delay just so the cool loading animation is seen
            setTimeout(() => {
                showResults(data);
            }, 600);

        } catch (error) {
            console.error("Error:", error);
            alert("An error occurred during prediction: " + error.message);
            // Reset UI on error
            form.style.display = 'block';
            loadingContainer.style.display = 'none';
        }
    }

    function showResults(data) {
        // Hide loading, show results
        loadingContainer.style.display = 'none';
        resultSection.style.display = 'block';

        // Update UI Text
        predictionValue.innerText = data.class;

        // Dynamically shift colors based on the disease 'status'
        predictionValue.className = 'prediction-value'; // reset classes
        if (data.original_class.includes('healthy')) {
            predictionValue.classList.add('status-healthy');
        } else if (data.original_class.includes('Early_blight') || data.original_class.includes('rust')) {
            predictionValue.classList.add('status-warning');
        } else {
            predictionValue.classList.add('status-danger');
        }

        // Animate confidence bar after a micro-delay for CSS transition
        setTimeout(() => {
            confidenceBar.style.width = data.confidence + '%';

            // Match the bar color to the status color
            if (data.original_class.includes('healthy')) {
                confidenceBar.style.background = 'linear-gradient(90deg, #10b981, #34d399)';
            } else if (data.original_class.includes('Early_blight') || data.original_class.includes('rust')) {
                confidenceBar.style.background = 'linear-gradient(90deg, #f59e0b, #fbbf24)';
            } else {
                confidenceBar.style.background = 'linear-gradient(90deg, #ef4444, #f87171)';
            }

            // Animate confidence number smoothly
            animateValue(confidenceTextVal, 0, data.confidence, 1000);
        }, 50);
    }

    // Let user reset by clicking the result image
    imagePreview.addEventListener('click', () => {
        form.style.display = 'block';
        resultSection.style.display = 'none';
        confidenceBar.style.width = '0%';
        fileInput.value = ''; // clear input
    });

    // Pure JS Number Animation
    function animateValue(obj, start, end, duration) {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            obj.innerHTML = (progress * (end - start) + start).toFixed(2);
            if (progress < 1) {
                window.requestAnimationFrame(step);
            }
        };
        window.requestAnimationFrame(step);
    }
});
