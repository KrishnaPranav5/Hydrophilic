document.addEventListener("DOMContentLoaded", function () {
    const districtSelectBtn = document.getElementById("districtSelectBtn");
    const waterBodySelectBtn = document.getElementById("waterBodySelectBtn");
    const statusMessageEl = document.getElementById("historicalStatusMessage");

    const summarySection = document.getElementById("historicalSummarySection");
    const summaryWaterBodyEl = document.getElementById("summaryWaterBody");
    const summaryDistrictEl = document.getElementById("summaryDistrict");
    const summarySourceEl = document.getElementById("summarySource");
    const summaryTotalSamplesEl = document.getElementById("summaryTotalSamples");
    const summaryDateRangeEl = document.getElementById("summaryDateRange");
    const summaryPredictionCountsEl = document.getElementById("summaryPredictionCounts");

    const chartsSection = document.getElementById("historicalChartsSection");
    const parameterSelect = document.getElementById("parameterSelect");

    const probChartImg = document.getElementById("probChartImg");
    const probChartMsg = document.getElementById("probChartMessage");
    const paramChartImg = document.getElementById("paramChartImg");
    const paramChartMsg = document.getElementById("paramChartMessage");
    const distChartImg = document.getElementById("distChartImg");
    const distChartMsg = document.getElementById("distChartMessage");
    const turbidityChartImg = document.getElementById("turbidityChartImg");
    const turbidityChartMsg = document.getElementById("turbidityChartMessage");

    const districtDialog = document.getElementById("districtDialog");
    const closeDistrictDialogBtn = document.getElementById("closeDistrictDialogBtn");
    const districtSearchInput = document.getElementById("districtSearchInput");
    const districtListEl = document.getElementById("districtList");

    const waterBodyDialog = document.getElementById("waterBodyDialog");
    const closeWaterBodyDialogBtn = document.getElementById("closeWaterBodyDialogBtn");
    const waterBodyDialogSubtitle = document.getElementById("waterBodyDialogSubtitle");
    const waterBodySearchInput = document.getElementById("waterBodySearchInput");
    const waterBodyListEl = document.getElementById("waterBodyList");

    if (!districtSelectBtn || !waterBodySelectBtn || !districtDialog || !waterBodyDialog) {
        return;
    }

    // Application state.
    let allDistricts = [];
    let districtsLoaded = false;
    let availableWaterBodies = [];
    let waterBodiesLoaded = false;

    let selectedDistrictId = null;
    let selectedDistrictName = "";
    let selectedWaterBodyName = "";
    let selectedSource = "";

    // Request ID guards prevent delayed responses from overwriting newer selections.
    let waterBodiesRequestId = 0;
    let summaryRequestId = 0;
    let reportsRequestId = 0;
    let parameterRequestId = 0;

    function showErrorMessage(message) {
        if (!statusMessageEl) {
            return;
        }
        statusMessageEl.textContent = message;
        statusMessageEl.hidden = false;
    }

    function clearErrorMessage() {
        if (!statusMessageEl) {
            return;
        }
        statusMessageEl.textContent = "";
        statusMessageEl.hidden = true;
    }

    function resetParameterDropdown() {
        if (parameterSelect) {
            parameterSelect.value = "pH";
        }
    }

    function setChartMessage(imgEl, msgEl, text, isError) {
        if (imgEl) {
            imgEl.hidden = true;
            imgEl.removeAttribute("src");
        }
        if (msgEl) {
            msgEl.textContent = text;
            msgEl.className = isError ? "chart-state-msg is-error" : "chart-state-msg";
            msgEl.hidden = false;
        }
    }

    function setChartImage(imgEl, msgEl, imageUrl, altText) {
        if (!imgEl) {
            return;
        }
        if (msgEl) {
            msgEl.hidden = true;
            msgEl.textContent = "";
        }
        imgEl.alt = altText;
        imgEl.onerror = function () {
            setChartMessage(imgEl, msgEl, "Unable to load graph image.", true);
        };
        imgEl.src = imageUrl;
        imgEl.hidden = false;
    }

    function clearAllCharts() {
        setChartMessage(probChartImg, probChartMsg, "", false);
        setChartMessage(paramChartImg, paramChartMsg, "", false);
        setChartMessage(distChartImg, distChartMsg, "", false);
        setChartMessage(turbidityChartImg, turbidityChartMsg, "", false);
    }

    function setAllChartsLoading() {
        setChartMessage(probChartImg, probChartMsg, "Checking prediction trend...", false);
        setChartMessage(paramChartImg, paramChartMsg, "Generating pH trend graph...", false);
        setChartMessage(distChartImg, distChartMsg, "Checking prediction distribution...", false);
        setChartMessage(turbidityChartImg, turbidityChartMsg, "Generating turbidity trend graph...", false);
    }

    function hideSummaryAndCharts() {
        clearAllCharts();
        if (summarySection) {
            summarySection.hidden = true;
        }
        if (chartsSection) {
            chartsSection.hidden = true;
        }
    }

    function renderDistrictList(filterText) {
        districtListEl.innerHTML = "";

        if (!districtsLoaded) {
            const loading = document.createElement("p");
            loading.className = "dialog-empty-msg";
            loading.textContent = "Loading districts...";
            districtListEl.appendChild(loading);
            return;
        }

        const query = filterText.trim().toLowerCase();
        const matches = allDistricts.filter(function (d) {
            return d.district_name.toLowerCase().includes(query);
        });

        if (matches.length === 0) {
            const empty = document.createElement("p");
            empty.className = "dialog-empty-msg";
            empty.textContent = "No matching districts found";
            districtListEl.appendChild(empty);
            return;
        }

        matches.forEach(function (district) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "dialog-item-btn";
            btn.textContent = district.district_name;

            btn.addEventListener("click", function () {
                selectDistrict(district);
                districtDialog.close();
            });

            districtListEl.appendChild(btn);
        });
    }

    function renderWaterBodyList(filterText) {
        waterBodyListEl.innerHTML = "";

        if (!waterBodiesLoaded) {
            const loading = document.createElement("p");
            loading.className = "dialog-empty-msg";
            loading.textContent = "Loading sampling locations...";
            waterBodyListEl.appendChild(loading);
            return;
        }

        if (availableWaterBodies.length === 0) {
            const empty = document.createElement("p");
            empty.className = "dialog-empty-msg";
            empty.textContent = "No sampling locations available";
            waterBodyListEl.appendChild(empty);
            return;
        }

        const query = filterText.trim().toLowerCase();
        const matches = availableWaterBodies.filter(function (loc) {
            return loc.water_body_name.toLowerCase().includes(query);
        });

        if (matches.length === 0) {
            const empty = document.createElement("p");
            empty.className = "dialog-empty-msg";
            empty.textContent = "No matching water bodies found";
            waterBodyListEl.appendChild(empty);
            return;
        }

        matches.forEach(function (loc) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "dialog-item-btn";

            const nameSpan = document.createElement("span");
            nameSpan.className = "dialog-item-name";
            nameSpan.textContent = loc.water_body_name;

            const sourceSpan = document.createElement("span");
            sourceSpan.className = "source-tag";
            sourceSpan.textContent = loc.source;

            btn.appendChild(nameSpan);
            btn.appendChild(sourceSpan);

            btn.addEventListener("click", function () {
                selectWaterBody(loc);
                waterBodyDialog.close();
            });

            waterBodyListEl.appendChild(btn);
        });
    }

    function loadDistrictsIfNeeded() {
        if (districtsLoaded) {
            renderDistrictList(districtSearchInput.value);
            return;
        }

        renderDistrictList("");
        fetch("/api/districts")
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                allDistricts = data.districts || [];
                districtsLoaded = true;
                renderDistrictList(districtSearchInput.value);
            })
            .catch(function () {
                districtListEl.innerHTML = "";
                const err = document.createElement("p");
                err.className = "dialog-empty-msg";
                err.textContent = "Unable to load districts from the database.";
                districtListEl.appendChild(err);
            });
    }

    function loadWaterBodiesForDistrict(districtId) {
        const reqId = ++waterBodiesRequestId;
        waterBodiesLoaded = false;
        availableWaterBodies = [];
        renderWaterBodyList("");

        fetch("/api/districts/" + encodeURIComponent(districtId) + "/water-bodies")
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                if (reqId !== waterBodiesRequestId) {
                    return;
                }
                availableWaterBodies = data.water_bodies || [];
                waterBodiesLoaded = true;
                renderWaterBodyList(waterBodySearchInput.value);
            })
            .catch(function () {
                if (reqId !== waterBodiesRequestId) {
                    return;
                }
                waterBodyListEl.innerHTML = "";
                const err = document.createElement("p");
                err.className = "dialog-empty-msg";
                err.textContent = "Unable to load water bodies for this district.";
                waterBodyListEl.appendChild(err);
            });
    }

    function selectDistrict(district) {
        selectedDistrictId = district.district_id;
        selectedDistrictName = district.district_name;

        // Clear dependent water body selection and invalidate pending summary/graph requests.
        selectedWaterBodyName = "";
        selectedSource = "";
        summaryRequestId++;
        reportsRequestId++;
        parameterRequestId++;

        districtSelectBtn.textContent = district.district_name;
        districtSelectBtn.classList.remove("is-placeholder");

        waterBodySelectBtn.disabled = false;
        waterBodySelectBtn.textContent = "Click to select a water body";
        waterBodySelectBtn.classList.add("is-placeholder");

        clearErrorMessage();
        hideSummaryAndCharts();
        resetParameterDropdown();

        loadWaterBodiesForDistrict(district.district_id);
    }

    function populateHistoricalSummary(summary) {
        summaryWaterBodyEl.textContent = summary.water_body_name;
        summaryDistrictEl.textContent = summary.district_name;
        summarySourceEl.textContent = summary.source;
        summaryTotalSamplesEl.textContent = String(summary.total_samples);
        summaryDateRangeEl.textContent =
            summary.min_sample_date && summary.max_sample_date
                ? summary.min_sample_date + " to " + summary.max_sample_date
                : "No sample dates";
        summaryPredictionCountsEl.textContent =
            summary.predicted_samples +
            " predicted / " +
            summary.unpredicted_samples +
            " unpredicted";
    }

    function renderGraphSlot(imgEl, msgEl, graphData, altText) {
        if (graphData && graphData.available && graphData.image_url) {
            setChartImage(imgEl, msgEl, graphData.image_url, altText);
        } else {
            const msg = (graphData && graphData.message) || "Graph not available.";
            setChartMessage(imgEl, msgEl, msg, false);
        }
    }

    function loadHistoricalReports(location, sumReqId) {
        const reqId = ++reportsRequestId;
        const initialParamReqId = ++parameterRequestId;
        setAllChartsLoading();

        fetch("/api/historical/reports", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                district_id: selectedDistrictId,
                water_body_name: location.water_body_name,
                source: location.source,
            }),
        })
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                if (reqId !== reportsRequestId) {
                    return;
                }
                if (sumReqId === summaryRequestId && data.summary) {
                    populateHistoricalSummary(data.summary);
                    if (summarySection) {
                        summarySection.hidden = false;
                    }
                }
                const graphs = data.graphs || {};
                renderGraphSlot(
                    probChartImg,
                    probChartMsg,
                    graphs.probability_trend,
                    "Safe and Unsafe Probability Trend for " + location.water_body_name
                );
                if (initialParamReqId === parameterRequestId) {
                    renderGraphSlot(
                        paramChartImg,
                        paramChartMsg,
                        graphs.parameter_trend,
                        "pH Trend for " + location.water_body_name
                    );
                }
                renderGraphSlot(
                    distChartImg,
                    distChartMsg,
                    graphs.prediction_distribution,
                    "Safe and Unsafe Prediction Distribution for " + location.water_body_name
                );
                renderGraphSlot(
                    turbidityChartImg,
                    turbidityChartMsg,
                    graphs.turbidity_trend,
                    "Turbidity Trend for " + location.water_body_name
                );
            })
            .catch(function () {
                if (reqId !== reportsRequestId) {
                    return;
                }
                if (sumReqId === summaryRequestId && summarySection) {
                    summarySection.hidden = true;
                }
                showErrorMessage("Unable to process predictions or generate historical reports.");
                setChartMessage(probChartImg, probChartMsg, "Unable to generate graph.", true);
                if (initialParamReqId === parameterRequestId) {
                    setChartMessage(paramChartImg, paramChartMsg, "Unable to generate graph.", true);
                }
                setChartMessage(distChartImg, distChartMsg, "Unable to generate graph.", true);
                setChartMessage(turbidityChartImg, turbidityChartMsg, "Unable to generate graph.", true);
            });
    }

    function selectWaterBody(location) {
        selectedWaterBodyName = location.water_body_name;
        selectedSource = location.source;

        waterBodySelectBtn.textContent = location.water_body_name;
        waterBodySelectBtn.classList.remove("is-placeholder");

        clearErrorMessage();
        hideSummaryAndCharts();
        resetParameterDropdown();

        const reqId = ++summaryRequestId;
        reportsRequestId++;
        parameterRequestId++;

        if (chartsSection) {
            chartsSection.hidden = false;
        }
        loadHistoricalReports(location, reqId);
    }

    function loadSelectedParameterGraph(parameterValue) {
        if (selectedDistrictId === null || !selectedWaterBodyName || !selectedSource) {
            return;
        }

        const reqId = ++parameterRequestId;
        const displayLabel = parameterSelect.options[parameterSelect.selectedIndex].textContent;
        setChartMessage(
            paramChartImg,
            paramChartMsg,
            "Generating " + displayLabel + " trend graph...",
            false
        );

        fetch("/api/historical/parameter", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                district_id: selectedDistrictId,
                water_body_name: selectedWaterBodyName,
                source: selectedSource,
                parameter: parameterValue,
            }),
        })
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                if (reqId !== parameterRequestId) {
                    return;
                }
                renderGraphSlot(
                    paramChartImg,
                    paramChartMsg,
                    data,
                    data.display_name + " Trend for " + selectedWaterBodyName
                );
            })
            .catch(function () {
                if (reqId !== parameterRequestId) {
                    return;
                }
                setChartMessage(
                    paramChartImg,
                    paramChartMsg,
                    "Unable to generate " + displayLabel + " trend graph.",
                    true
                );
            });
    }

    // District modal events.
    districtSelectBtn.addEventListener("click", function () {
        districtSearchInput.value = "";
        districtDialog.showModal();
        districtSearchInput.focus();
        loadDistrictsIfNeeded();
    });

    closeDistrictDialogBtn.addEventListener("click", function () {
        districtDialog.close();
    });

    districtSearchInput.addEventListener("input", function () {
        renderDistrictList(districtSearchInput.value);
    });

    // Water body modal events.
    waterBodySelectBtn.addEventListener("click", function () {
        if (selectedDistrictId === null) {
            return;
        }
        waterBodySearchInput.value = "";
        waterBodyDialogSubtitle.textContent = "District: " + selectedDistrictName;
        renderWaterBodyList("");
        waterBodyDialog.showModal();
        waterBodySearchInput.focus();
    });

    closeWaterBodyDialogBtn.addEventListener("click", function () {
        waterBodyDialog.close();
    });

    waterBodySearchInput.addEventListener("input", function () {
        renderWaterBodyList(waterBodySearchInput.value);
    });

    // Parameter dropdown regenerates ONLY Graph 2 (Water Quality Parameter Trend).
    if (parameterSelect) {
        parameterSelect.addEventListener("change", function () {
            loadSelectedParameterGraph(parameterSelect.value);
        });
    }
});
