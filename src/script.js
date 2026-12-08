let modelPromise;
let scalersPromise;

async function loadPredictionAssets() {
    if (!modelPromise) {
        modelPromise = tf.loadLayersModel(new URL('./model/model.json', document.baseURI).href);
    }
    if (!scalersPromise) {
        scalersPromise = fetch(new URL('./scalers.json', document.baseURI).href).then(response => {
            if (!response.ok) {
                throw new Error(`Could not load scaler data (${response.status}).`);
            }
            return response.json();
        });
    }

    const [model, scalers] = await Promise.all([modelPromise, scalersPromise]);
    if (scalers.data.scale.length !== 7 || scalers.data.min.length !== 7 ||
        scalers.target.scale.length !== 1 || scalers.target.min.length !== 1) {
        throw new Error('The model scaler data has an unexpected shape.');
    }
    return { model, scalers };
}

async function runPrediction() {
    const name = document.getElementById('name').value.trim();
    const values = ['gender', 'age', 'tc', 'hdl', 'smoke', 'bpm', 'diab']
        .map(id => Number(document.getElementById(id).value));

    if (name.length < 2 || values.some(value => !Number.isFinite(value)) ||
        values[1] < 1 || values[1] > 120 || values[2] <= 0 || values[3] <= 0) {
        alert('Please fill in all fields with valid values.');
        return;
    }

    document.getElementById('form-section').classList.add('hidden');
    document.getElementById('loading').classList.remove('hidden');

    try {
        const { model, scalers } = await loadPredictionAssets();
        const scaledValues = values.map((value, index) =>
            value * scalers.data.scale[index] + scalers.data.min[index]);
        const input = tf.tensor2d([scaledValues]);
        const prediction = model.predict(input);
        const output = Array.isArray(prediction) ? prediction[0] : prediction;

        try {
            const scaledScore = (await output.data())[0];
            const score = (scaledScore - scalers.target.min[0]) / scalers.target.scale[0];
            if (!Number.isFinite(score)) {
                throw new Error('The model returned an invalid prediction.');
            }
            showResult(name, score);
        } finally {
            input.dispose();
            output.dispose();
            if (Array.isArray(prediction)) {
                prediction.slice(1).forEach(tensor => tensor.dispose());
            }
        }
    } catch (error) {
        console.error('Prediction failed:', error);
        document.getElementById('loading').classList.add('hidden');
        document.getElementById('form-section').classList.remove('hidden');
        alert(`Prediction failed: ${error.message}`);
    }
}

function showResult(name, value) {
    document.getElementById('loading').classList.add('hidden');
    document.getElementById('result-section').classList.remove('hidden');

    document.getElementById('res-name').innerText = name;
    
    if (value === undefined || value === null) {
        alert("Prediction failed. Please try again.");
        location.reload();
        return;
    }

    const scoreElement = document.getElementById('res-score');
    scoreElement.innerText = value.toFixed(2);

    if (value < 0.3) {
        scoreElement.style.color = "#10b981"; 
    } else if (value < 0.7) {
        scoreElement.style.color = "#f59e0b"; 
    } else {
        scoreElement.style.color = "#ef4444"; 
    }

}
