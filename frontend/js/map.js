document.addEventListener("DOMContentLoaded", function () {
    const mapViewport = document.getElementById("mapViewport");
    const mapStage = document.getElementById("mapStage");
    const mapVisualLayer = document.getElementById("mapVisualLayer");
    const mapHitImage = document.getElementById("mapHitImage");
    const mapElement = document.getElementById("telanganaDistrictMap");
    const mapTooltip = document.getElementById("mapTooltip");
    const mapAssessmentLabel = document.getElementById("mapAssessmentLabel");
    const mapLoadStatus = document.getElementById("mapLoadStatus");
    const districtInfoContent = document.getElementById("districtInfoContent");

    if (!mapViewport || !mapStage || !mapVisualLayer || !mapHitImage || !mapElement) {
        return;
    }

    const STATUS_CLASSES = ["is-safe", "is-moderate", "is-critical", "is-unclassified"];

    let mapMetadata = null;
    let districtById = new Map();
    let visualElementsById = new Map();
    let areaElements = [];
    let hoveredDistrictId = null;

    // Underlying Latest Recorded District Assessment data populated from /api/map/summary and /predict.
    // Kept strictly separate from temporary selection-driven map highlight state.
    const latestDistrictSummaryCache = new Map();
    const predictedDistrictIds = new Set();

    // Active selection state and stale-response guards.
    let selectedDistrictId = null;
    let activeSelectionHighlight = null;
    let selectedWaterBody = null;
    let selectedSource = null;
    let selectedYear = null;

    let summaryRequestId = 0;
    let waterBodyRequestId = 0;
    let monthsRequestId = 0;
    let predictionRequestId = 0;

    // Panel section element references created when a district is clicked.
    let summarySectionEl = null;
    let waterBodySectionEl = null;
    let monthsSectionEl = null;
    let predictionSectionEl = null;

    function formatProbabilityPercent(prob) {
        if (prob === null || prob === undefined || Number.isNaN(Number(prob))) {
            return "Prediction not available";
        }
        return (Number(prob) * 100).toFixed(1) + "%";
    }

    function formatAssessmentPeriod(monthLabel, year) {
        if (monthLabel && year !== null && year !== undefined) {
            return monthLabel + " " + year;
        }
        if (year !== null && year !== undefined) {
            return String(year);
        }
        return "No sampling data";
    }

    function getBadgeClass(label) {
        if (label === "Safe") {
            return "badge-safe";
        }
        if (label === "Moderate") {
            return "badge-moderate";
        }
        if (label === "Critical" || label === "Unsafe") {
            return "badge-critical";
        }
        return "badge-unclassified";
    }

    function getProgressBarClass(category) {
        if (category === "Safe") {
            return "is-safe";
        }
        if (category === "Moderate") {
            return "is-moderate";
        }
        if (category === "Critical") {
            return "is-critical";
        }
        return "is-unclassified";
    }

    function categoryToTintClass(category) {
        if (category === "Safe") {
            return "is-safe";
        }
        if (category === "Moderate") {
            return "is-moderate";
        }
        if (category === "Critical") {
            return "is-critical";
        }
        return "is-unclassified";
    }

    function buildLatestSelectionHighlight(districtId, summary) {
        const district = districtById.get(districtId);
        return {
            districtId: districtId,
            districtName: (summary && summary.district_name) || (district && district.district_name) || "",
            scope: "district_latest",
            category: (summary && summary.classification) || "Unclassified",
            waterBodyName: null,
            source: null,
            year: summary ? summary.assessment_year : null,
            month: summary ? summary.assessment_month : null,
            monthLabel: summary ? summary.assessment_month_label : null,
            safeProbability: summary ? summary.average_safe_probability : null,
        };
    }

    function syncDistrictVisualState(districtId) {
        const item = visualElementsById.get(districtId);
        if (!item) {
            return;
        }

        const isSelected = districtId === selectedDistrictId;
        const isHovered = districtId === hoveredDistrictId;

        item.classList.toggle("is-selected", isSelected);
        item.classList.toggle("is-hovered", isHovered);

        STATUS_CLASSES.forEach(function (cls) {
            item.classList.remove(cls);
        });

        let activeCategory = null;
        if (isSelected) {
            if (activeSelectionHighlight && activeSelectionHighlight.districtId === districtId) {
                activeCategory = activeSelectionHighlight.category || "Unclassified";
            } else {
                const summary = latestDistrictSummaryCache.get(districtId);
                activeCategory = (summary && summary.classification) || "Unclassified";
            }
        } else if (isHovered) {
            const summary = latestDistrictSummaryCache.get(districtId);
            activeCategory = (summary && summary.classification) || "Unclassified";
        }

        if (activeCategory) {
            item.classList.add(categoryToTintClass(activeCategory));
        }
    }

    function renderMapAssessmentLabel() {
        if (!mapAssessmentLabel) {
            return;
        }
        mapAssessmentLabel.innerHTML = "";

        if (selectedDistrictId === null || !activeSelectionHighlight) {
            const placeholder = document.createElement("span");
            placeholder.className = "map-assessment-placeholder";
            placeholder.textContent =
                "All districts shown in neutral grey. Hover a district for its latest recorded category, or click to select.";
            mapAssessmentLabel.appendChild(placeholder);
            return;
        }

        const mainGroup = document.createElement("div");
        mainGroup.className = "map-assessment-main";

        const districtEl = document.createElement("span");
        districtEl.className = "map-assessment-district";
        districtEl.textContent = activeSelectionHighlight.districtName;
        mainGroup.appendChild(districtEl);

        const scopeEl = document.createElement("span");
        const isMonthly = activeSelectionHighlight.scope === "water_body_month";
        scopeEl.className = "scope-pill " + (isMonthly ? "scope-monthly" : "scope-district");
        scopeEl.textContent = isMonthly
            ? "Monthly Water-Body Assessment"
            : "Latest District Assessment";
        mainGroup.appendChild(scopeEl);

        const detailParts = [];
        if (isMonthly && activeSelectionHighlight.waterBodyName && activeSelectionHighlight.source) {
            detailParts.push(
                activeSelectionHighlight.waterBodyName + " (" + activeSelectionHighlight.source + ")"
            );
        }
        detailParts.push(
            formatAssessmentPeriod(activeSelectionHighlight.monthLabel, activeSelectionHighlight.year)
        );

        const detailEl = document.createElement("span");
        detailEl.className = "map-assessment-detail";
        detailEl.textContent = detailParts.join(" • ");
        mainGroup.appendChild(detailEl);

        const metricsGroup = document.createElement("div");
        metricsGroup.className = "map-assessment-metrics";

        const badgeEl = document.createElement("span");
        badgeEl.className = "status-badge " + getBadgeClass(activeSelectionHighlight.category);
        badgeEl.textContent = activeSelectionHighlight.category;
        metricsGroup.appendChild(badgeEl);

        const probEl = document.createElement("span");
        probEl.className = "map-assessment-prob";
        probEl.textContent =
            activeSelectionHighlight.safeProbability !== null &&
            activeSelectionHighlight.safeProbability !== undefined
                ? formatProbabilityPercent(activeSelectionHighlight.safeProbability) + " safe"
                : "Prediction not available";
        metricsGroup.appendChild(probEl);

        mapAssessmentLabel.appendChild(mainGroup);
        mapAssessmentLabel.appendChild(metricsGroup);
    }

    function restoreSelectedDistrictToLatestAssessment() {
        if (selectedDistrictId === null) {
            activeSelectionHighlight = null;
            renderMapAssessmentLabel();
            return;
        }
        const summary = latestDistrictSummaryCache.get(selectedDistrictId) || null;
        activeSelectionHighlight = buildLatestSelectionHighlight(selectedDistrictId, summary);
        syncDistrictVisualState(selectedDistrictId);
        renderMapAssessmentLabel();
        if (hoveredDistrictId === selectedDistrictId && mapTooltip && !mapTooltip.hidden) {
            mapTooltip.textContent = getTooltipLabel(selectedDistrictId);
        }
    }

    function getTooltipLabel(districtId) {
        const district = districtById.get(districtId);
        if (!district) {
            return "";
        }

        if (
            districtId === selectedDistrictId &&
            activeSelectionHighlight &&
            activeSelectionHighlight.scope === "water_body_month"
        ) {
            const locationText =
                activeSelectionHighlight.waterBodyName +
                " (" +
                activeSelectionHighlight.source +
                ")";
            const periodText = formatAssessmentPeriod(
                activeSelectionHighlight.monthLabel,
                activeSelectionHighlight.year
            );
            const probText =
                activeSelectionHighlight.safeProbability !== null &&
                activeSelectionHighlight.safeProbability !== undefined
                    ? formatProbabilityPercent(activeSelectionHighlight.safeProbability) + " safe"
                    : "Prediction not available";
            return (
                district.district_name +
                " — Monthly Water-Body Assessment | " +
                locationText +
                " • " +
                periodText +
                " | " +
                activeSelectionHighlight.category +
                " (" +
                probText +
                ")"
            );
        }

        const summary = latestDistrictSummaryCache.get(districtId);
        if (!summary) {
            return district.district_name + " — Latest District Assessment";
        }

        const latestPeriod = formatAssessmentPeriod(
            summary.assessment_month_label,
            summary.assessment_year
        );
        const resultText =
            summary.average_safe_probability !== null &&
            summary.average_safe_probability !== undefined
                ? summary.classification +
                  " (" +
                  formatProbabilityPercent(summary.average_safe_probability) +
                  " safe)"
                : (summary.classification || "Unclassified") + " (Prediction not available)";

        return (
            district.district_name +
            " — Latest District Assessment (" +
            latestPeriod +
            ") | " +
            resultText
        );
    }

    function showTooltipAt(text, clientX, clientY) {
        if (!mapTooltip) {
            return;
        }
        const stageRect = mapStage.getBoundingClientRect();
        mapTooltip.textContent = text;
        mapTooltip.hidden = false;

        const tipWidth = mapTooltip.offsetWidth;
        const tipHeight = mapTooltip.offsetHeight;
        let left = clientX - stageRect.left + 12;
        let top = clientY - stageRect.top - tipHeight - 10;

        if (left + tipWidth > stageRect.width - 8) {
            left = Math.max(8, clientX - stageRect.left - tipWidth - 12);
        }
        if (top < 8) {
            top = Math.min(stageRect.height - tipHeight - 8, clientY - stageRect.top + 16);
        }

        mapTooltip.style.left = left + "px";
        mapTooltip.style.top = top + "px";
    }

    function showTooltipForDistrictCenter(districtId) {
        const item = visualElementsById.get(districtId);
        if (!item) {
            return;
        }
        const rect = item.getBoundingClientRect();
        showTooltipAt(
            getTooltipLabel(districtId),
            rect.left + rect.width / 2,
            rect.top + rect.height / 2
        );
    }

    function hideTooltip() {
        if (mapTooltip) {
            mapTooltip.hidden = true;
        }
    }

    function setHoveredDistrict(districtId, pointerEvent) {
        const previousHoverId = hoveredDistrictId;
        hoveredDistrictId = districtId;

        if (previousHoverId !== null && previousHoverId !== districtId) {
            syncDistrictVisualState(previousHoverId);
        }

        if (districtId === null) {
            hideTooltip();
            return;
        }

        syncDistrictVisualState(districtId);

        const label = getTooltipLabel(districtId);
        if (!label) {
            return;
        }

        if (pointerEvent) {
            showTooltipAt(label, pointerEvent.clientX, pointerEvent.clientY);
        } else {
            showTooltipForDistrictCenter(districtId);
        }
    }

    function createSummaryItem(labelText, valueText) {
        const row = document.createElement("div");
        row.className = "summary-row";

        const label = document.createElement("span");
        label.className = "summary-label";
        label.textContent = labelText;

        const value = document.createElement("span");
        value.className = "summary-value";
        value.textContent = valueText;

        row.appendChild(label);
        row.appendChild(value);
        return row;
    }

    function renderDistrictSummary(summary) {
        if (!summarySectionEl) {
            return;
        }
        summarySectionEl.innerHTML = "";

        const sectionHeading = document.createElement("h3");
        sectionHeading.textContent = "Latest Recorded District Assessment";
        summarySectionEl.appendChild(sectionHeading);

        const headerRow = document.createElement("div");
        headerRow.className = "district-header-row";

        const nameEl = document.createElement("span");
        nameEl.className = "selected-district-name";
        nameEl.textContent = summary.district_name;

        const badgeEl = document.createElement("span");
        badgeEl.className = "status-badge " + getBadgeClass(summary.classification);
        badgeEl.textContent = summary.classification;

        headerRow.appendChild(nameEl);
        headerRow.appendChild(badgeEl);

        const periodText = formatAssessmentPeriod(
            summary.assessment_month_label,
            summary.assessment_year
        );
        const recordedCount =
            summary.recorded_samples !== undefined && summary.recorded_samples !== null
                ? summary.recorded_samples
                : summary.total_samples;

        const subtitle = document.createElement("p");
        subtitle.className = "info-subtitle";
        if (recordedCount === 0) {
            subtitle.textContent =
                "No sampling records available for this district. Classification remains Unclassified.";
        } else if (summary.valid_prediction_count === 0) {
            subtitle.textContent =
                "Latest recorded period (" +
                periodText +
                ") has no valid predictions yet. District classification remains Unclassified without falling back to older months.";
        } else if (summary.valid_prediction_count < recordedCount) {
            subtitle.textContent =
                "Latest recorded period (" +
                periodText +
                ") partial coverage across all water bodies and sources: " +
                summary.valid_prediction_count +
                " of " +
                recordedCount +
                " samples predicted (model estimate on demonstration data, not an official water safety certification).";
        } else {
            subtitle.textContent =
                "Latest recorded period (" +
                periodText +
                ") complete coverage across all water bodies and sources (" +
                summary.valid_prediction_count +
                " / " +
                recordedCount +
                " samples). Model estimate on demonstration data, not an official water safety certification.";
        }

        const list = document.createElement("div");
        list.className = "summary-list";

        list.appendChild(
            createSummaryItem("Assessment Year", summary.assessment_year !== null && summary.assessment_year !== undefined ? String(summary.assessment_year) : "N/A")
        );
        list.appendChild(
            createSummaryItem("Assessment Month", summary.assessment_month_label || "N/A")
        );
        list.appendChild(
            createSummaryItem(
                "Avg. Safe Probability",
                formatProbabilityPercent(summary.average_safe_probability)
            )
        );
        list.appendChild(
            createSummaryItem(
                "Avg. Unsafe Probability",
                formatProbabilityPercent(summary.average_unsafe_probability)
            )
        );
        list.appendChild(
            createSummaryItem("Recorded Samples", String(recordedCount))
        );
        list.appendChild(
            createSummaryItem("Valid Predicted Samples", String(summary.valid_prediction_count))
        );
        list.appendChild(
            createSummaryItem(
                "Prediction Coverage",
                summary.prediction_coverage_percent !== null &&
                summary.prediction_coverage_percent !== undefined
                    ? Number(summary.prediction_coverage_percent).toFixed(1) +
                      "% (" +
                      summary.valid_prediction_count +
                      " / " +
                      recordedCount +
                      ")"
                    : "No recorded samples"
            )
        );
        list.appendChild(
            createSummaryItem("Unpredicted Samples", String(summary.unpredicted_samples))
        );
        list.appendChild(
            createSummaryItem("Distinct Locations", String(summary.distinct_locations))
        );

        summarySectionEl.appendChild(headerRow);
        summarySectionEl.appendChild(subtitle);
        summarySectionEl.appendChild(list);
    }

    function renderWaterBodyList(data) {
        if (!waterBodySectionEl) {
            return;
        }
        waterBodySectionEl.innerHTML = "";

        const heading = document.createElement("h3");
        heading.textContent = "Water Body / Source";
        waterBodySectionEl.appendChild(heading);

        if (!data.water_bodies || data.water_bodies.length === 0) {
            const emptyMsg = document.createElement("p");
            emptyMsg.className = "placeholder-text";
            emptyMsg.textContent = "No sampling locations found for this district.";
            waterBodySectionEl.appendChild(emptyMsg);
            return;
        }

        const list = document.createElement("div");
        list.className = "water-body-list";
        list.setAttribute("role", "radiogroup");
        list.setAttribute("aria-label", "Available water bodies and sources");

        data.water_bodies.forEach(function (location, index) {
            const inputId = "wbOption_" + index;
            const label = document.createElement("label");
            label.className = "radio-option";
            label.setAttribute("for", inputId);

            const radio = document.createElement("input");
            radio.type = "radio";
            radio.id = inputId;
            radio.name = "waterBodyOption";
            radio.value = location.water_body_name + "||" + location.source;

            radio.addEventListener("change", function () {
                if (!radio.checked) {
                    return;
                }
                selectedWaterBody = location.water_body_name;
                selectedSource = location.source;
                selectedYear = null;
                onWaterBodyChanged();
            });

            const textWrap = document.createElement("div");
            textWrap.className = "radio-option-text";

            const nameSpan = document.createElement("span");
            nameSpan.className = "radio-primary";
            nameSpan.textContent = location.water_body_name;

            const sourceSpan = document.createElement("span");
            sourceSpan.className = "source-tag";
            sourceSpan.textContent = location.source;

            textWrap.appendChild(nameSpan);
            textWrap.appendChild(sourceSpan);

            label.appendChild(radio);
            label.appendChild(textWrap);
            list.appendChild(label);
        });

        waterBodySectionEl.appendChild(list);
    }

    function renderAvailableMonths(data) {
        if (!monthsSectionEl) {
            return;
        }
        monthsSectionEl.innerHTML = "";

        const heading = document.createElement("h3");
        heading.textContent = "Available Months";
        monthsSectionEl.appendChild(heading);

        const yearRow = document.createElement("div");
        yearRow.className = "year-row";

        if (data.available_years.length === 1) {
            yearRow.textContent = "Sampling Year: " + data.selected_year;
        } else if (data.available_years.length > 1) {
            const yearLabel = document.createElement("label");
            yearLabel.setAttribute("for", "samplingYearSelect");
            yearLabel.textContent = "Sampling Year:";

            const yearSelect = document.createElement("select");
            yearSelect.id = "samplingYearSelect";
            yearSelect.className = "year-select";

            data.available_years.forEach(function (yr) {
                const option = document.createElement("option");
                option.value = String(yr);
                option.textContent = String(yr);
                option.selected = yr === data.selected_year;
                yearSelect.appendChild(option);
            });

            yearSelect.addEventListener("change", function () {
                selectedYear = Number(yearSelect.value);
                onYearChanged();
            });

            yearRow.appendChild(yearLabel);
            yearRow.appendChild(yearSelect);
        }

        monthsSectionEl.appendChild(yearRow);

        if (!data.available_months || data.available_months.length === 0) {
            const emptyMsg = document.createElement("p");
            emptyMsg.className = "placeholder-text";
            emptyMsg.textContent = "No sampling data available";
            monthsSectionEl.appendChild(emptyMsg);
            return;
        }

        const grid = document.createElement("div");
        grid.className = "months-grid";
        grid.setAttribute("role", "radiogroup");
        grid.setAttribute("aria-label", "Available sampling months");

        data.available_months.forEach(function (item) {
            const inputId = "monthOption_" + item.month;
            const label = document.createElement("label");
            label.className = "month-option";
            label.setAttribute("for", inputId);

            const radio = document.createElement("input");
            radio.type = "radio";
            radio.id = inputId;
            radio.name = "monthOption";
            radio.value = String(item.month);

            radio.addEventListener("change", function () {
                if (!radio.checked) {
                    return;
                }
                loadMonthlyPrediction(item.month);
            });

            const textSpan = document.createElement("span");
            textSpan.textContent = item.label;

            label.appendChild(radio);
            label.appendChild(textSpan);
            grid.appendChild(label);
        });

        monthsSectionEl.appendChild(grid);
    }

    function renderMonthlyPredictionResult(data) {
        if (!predictionSectionEl) {
            return;
        }
        predictionSectionEl.innerHTML = "";
        predictionSectionEl.hidden = false;

        const heading = document.createElement("h3");
        heading.textContent = "Monthly Water Quality Prediction";
        predictionSectionEl.appendChild(heading);

        const box = document.createElement("div");
        box.className = "prediction-box";

        const titleEl = document.createElement("div");
        titleEl.className = "radio-primary";
        titleEl.textContent =
            data.water_body_name +
            " (" +
            data.source +
            ") — " +
            data.month_label +
            " " +
            data.year;
        box.appendChild(titleEl);

        const category = data.water_quality_category || "Unclassified";

        function createCategoryRow(catLabel) {
            const resultRow = document.createElement("div");
            resultRow.className = "district-header-row";

            const resultLabel = document.createElement("span");
            resultLabel.className = "summary-label";
            resultLabel.textContent = "Water Quality Category";

            const resultBadge = document.createElement("span");
            resultBadge.className = "status-badge " + getBadgeClass(catLabel);
            resultBadge.textContent = catLabel;

            resultRow.appendChild(resultLabel);
            resultRow.appendChild(resultBadge);
            return resultRow;
        }

        if (!data.prediction_available) {
            box.appendChild(createCategoryRow("Unclassified"));

            const msgEl = document.createElement("p");
            msgEl.className = "prediction-unavailable";
            msgEl.textContent = "Prediction not available";
            box.appendChild(msgEl);

            const countsEl = document.createElement("p");
            countsEl.className = "info-subtitle";
            countsEl.textContent =
                "Recorded samples: " +
                data.recorded_samples +
                " | Valid predicted samples: " +
                data.valid_prediction_count;
            box.appendChild(countsEl);

            predictionSectionEl.appendChild(box);
            if (data.district_id === selectedDistrictId) {
                activeSelectionHighlight = {
                    districtId: data.district_id,
                    districtName: data.district_name,
                    scope: "water_body_month",
                    category: "Unclassified",
                    waterBodyName: data.water_body_name,
                    source: data.source,
                    year: data.year,
                    month: data.month,
                    monthLabel: data.month_label,
                    safeProbability: null,
                };
                syncDistrictVisualState(data.district_id);
                renderMapAssessmentLabel();
                if (hoveredDistrictId === data.district_id && mapTooltip && !mapTooltip.hidden) {
                    mapTooltip.textContent = getTooltipLabel(data.district_id);
                }
            }
            if (window.HydrophilicAdvisor) {
                window.HydrophilicAdvisor.handleMonthlyPredictionSelection(data);
            }
            return;
        }

        if (data.result_type === "monthly_aggregate") {
            const aggNote = document.createElement("p");
            aggNote.className = "info-subtitle";
            aggNote.textContent = "Monthly aggregate across " + data.valid_prediction_count + " valid predicted samples.";
            box.appendChild(aggNote);
        }

        const hasProbabilities =
            data.safe_probability !== null &&
            data.safe_probability !== undefined &&
            data.unsafe_probability !== null &&
            data.unsafe_probability !== undefined;

        const effectiveCategory = hasProbabilities ? category : "Unclassified";
        box.appendChild(createCategoryRow(effectiveCategory));

        if (hasProbabilities) {
            const safePercentNum = Number(data.safe_probability) * 100;
            const unsafePercentNum = Number(data.unsafe_probability) * 100;

            const barWrap = document.createElement("div");
            barWrap.className = "probability-bar-wrap";

            const barHeader = document.createElement("div");
            barHeader.className = "probability-header";

            const safeLabelEl = document.createElement("span");
            safeLabelEl.textContent = "Safe Probability";

            const safePctEl = document.createElement("span");
            safePctEl.textContent = safePercentNum.toFixed(1) + "%";

            barHeader.appendChild(safeLabelEl);
            barHeader.appendChild(safePctEl);

            const progressEl = document.createElement("progress");
            progressEl.className = "probability-progress " + getProgressBarClass(effectiveCategory);
            progressEl.max = 100;
            progressEl.value = Math.max(0, Math.min(100, safePercentNum));
            progressEl.setAttribute("aria-label", "Predicted safe probability");

            barWrap.appendChild(barHeader);
            barWrap.appendChild(progressEl);
            box.appendChild(barWrap);

            const unsafeRow = document.createElement("p");
            unsafeRow.className = "info-subtitle";
            unsafeRow.textContent =
                "Unsafe Probability: " +
                unsafePercentNum.toFixed(1) +
                "% | Recorded samples: " +
                data.recorded_samples +
                " | Valid predicted samples: " +
                data.valid_prediction_count;
            box.appendChild(unsafeRow);
        } else {
            const probUnavailableRow = document.createElement("p");
            probUnavailableRow.className = "info-subtitle";
            probUnavailableRow.textContent =
                "Probability information unavailable | Recorded samples: " +
                data.recorded_samples +
                " | Complete predicted samples: " +
                data.valid_prediction_count;
            box.appendChild(probUnavailableRow);
        }

        predictionSectionEl.appendChild(box);
        if (data.district_id === selectedDistrictId) {
            activeSelectionHighlight = {
                districtId: data.district_id,
                districtName: data.district_name,
                scope: "water_body_month",
                category: effectiveCategory,
                waterBodyName: data.water_body_name,
                source: data.source,
                year: data.year,
                month: data.month,
                monthLabel: data.month_label,
                safeProbability: hasProbabilities ? Number(data.safe_probability) : null,
            };
            syncDistrictVisualState(data.district_id);
            renderMapAssessmentLabel();
            if (hoveredDistrictId === data.district_id && mapTooltip && !mapTooltip.hidden) {
                mapTooltip.textContent = getTooltipLabel(data.district_id);
            }
        }
        if (window.HydrophilicAdvisor) {
            window.HydrophilicAdvisor.handleMonthlyPredictionSelection(data);
        }
    }

    function showSectionLoading(sectionEl, titleText, messageText) {
        if (!sectionEl) {
            return;
        }
        sectionEl.hidden = false;
        sectionEl.innerHTML = "";
        if (titleText) {
            const heading = document.createElement("h3");
            heading.textContent = titleText;
            sectionEl.appendChild(heading);
        }
        const p = document.createElement("p");
        p.className = "info-loading";
        p.textContent = messageText;
        sectionEl.appendChild(p);
    }

    function showSectionError(sectionEl, titleText, errorText) {
        if (!sectionEl) {
            return;
        }
        sectionEl.hidden = false;
        sectionEl.innerHTML = "";
        if (titleText) {
            const heading = document.createElement("h3");
            heading.textContent = titleText;
            sectionEl.appendChild(heading);
        }
        const p = document.createElement("p");
        p.className = "info-error";
        p.textContent = errorText;
        sectionEl.appendChild(p);
    }

    function loadAvailableMonths(yearParam) {
        if (selectedDistrictId === null || !selectedWaterBody || !selectedSource) {
            return;
        }

        const targetDistrictId = selectedDistrictId;
        const reqId = ++monthsRequestId;
        predictionRequestId++;
        if (window.HydrophilicAdvisor) {
            window.HydrophilicAdvisor.clearSelection();
        }

        restoreSelectedDistrictToLatestAssessment();

        if (predictionSectionEl) {
            predictionSectionEl.hidden = true;
            predictionSectionEl.innerHTML = "";
        }
        showSectionLoading(monthsSectionEl, "Available Months", "Loading available months...");

        const params = new URLSearchParams({
            water_body_name: selectedWaterBody,
            source: selectedSource,
        });
        if (yearParam !== null && yearParam !== undefined) {
            params.set("year", String(yearParam));
        }

        fetch(
            "/api/districts/" +
                encodeURIComponent(targetDistrictId) +
                "/available-months?" +
                params.toString()
        )
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                if (reqId !== monthsRequestId || selectedDistrictId !== targetDistrictId) {
                    return;
                }
                selectedYear = data.selected_year;
                renderAvailableMonths(data);
            })
            .catch(function () {
                if (reqId !== monthsRequestId || selectedDistrictId !== targetDistrictId) {
                    return;
                }
                showSectionError(
                    monthsSectionEl,
                    "Available Months",
                    "Unable to load available months for this location."
                );
            });
    }

    function onWaterBodyChanged() {
        loadAvailableMonths(null);
    }

    function onYearChanged() {
        loadAvailableMonths(selectedYear);
    }

    function loadMonthlyPrediction(monthNumber) {
        if (
            selectedDistrictId === null ||
            !selectedWaterBody ||
            !selectedSource ||
            selectedYear === null
        ) {
            return;
        }

        const targetDistrictId = selectedDistrictId;
        const reqId = ++predictionRequestId;
        if (window.HydrophilicAdvisor) {
            window.HydrophilicAdvisor.clearSelection();
        }
        showSectionLoading(
            predictionSectionEl,
            "Monthly Water Quality Prediction",
            "Loading monthly prediction..."
        );

        const params = new URLSearchParams({
            water_body_name: selectedWaterBody,
            source: selectedSource,
            year: String(selectedYear),
            month: String(monthNumber),
        });

        fetch(
            "/api/districts/" +
                encodeURIComponent(targetDistrictId) +
                "/monthly-prediction?" +
                params.toString()
        )
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                if (
                    reqId !== predictionRequestId ||
                    selectedDistrictId !== targetDistrictId ||
                    data.district_id !== selectedDistrictId
                ) {
                    return;
                }
                renderMonthlyPredictionResult(data);
            })
            .catch(function () {
                if (reqId !== predictionRequestId || selectedDistrictId !== targetDistrictId) {
                    return;
                }
                showSectionError(
                    predictionSectionEl,
                    "Monthly Water Quality Prediction",
                    "Unable to load monthly prediction details."
                );
            });
    }

    function selectDistrict(districtId) {
        if (!districtInfoContent) {
            return;
        }

        const previousDistrictId = selectedDistrictId;
        selectedDistrictId = districtId;
        selectedWaterBody = null;
        selectedSource = null;
        selectedYear = null;

        if (window.HydrophilicAdvisor) {
            window.HydrophilicAdvisor.clearSelection();
        }
        const sumReqId = ++summaryRequestId;
        const wbReqId = ++waterBodyRequestId;
        monthsRequestId++;
        predictionRequestId++;

        if (previousDistrictId !== null && previousDistrictId !== districtId) {
            syncDistrictVisualState(previousDistrictId);
        }

        const initialSummary = latestDistrictSummaryCache.get(districtId) || null;
        activeSelectionHighlight = buildLatestSelectionHighlight(districtId, initialSummary);
        syncDistrictVisualState(districtId);
        renderMapAssessmentLabel();

        districtInfoContent.innerHTML = "";

        summarySectionEl = document.createElement("section");
        summarySectionEl.className = "info-section";

        waterBodySectionEl = document.createElement("section");
        waterBodySectionEl.className = "info-section";

        monthsSectionEl = document.createElement("section");
        monthsSectionEl.className = "info-section";
        monthsSectionEl.hidden = true;

        predictionSectionEl = document.createElement("section");
        predictionSectionEl.className = "info-section";
        predictionSectionEl.hidden = true;

        districtInfoContent.appendChild(summarySectionEl);
        districtInfoContent.appendChild(waterBodySectionEl);
        districtInfoContent.appendChild(monthsSectionEl);
        districtInfoContent.appendChild(predictionSectionEl);

        showSectionLoading(summarySectionEl, "Latest Recorded District Assessment", "Running prediction check and loading latest district assessment...");
        showSectionLoading(waterBodySectionEl, "Water Body / Source", "Loading sampling locations...");

        fetch("/api/districts/" + encodeURIComponent(districtId) + "/predict", {
            method: "POST",
        })
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (summary) {
                predictedDistrictIds.add(districtId);
                latestDistrictSummaryCache.set(districtId, summary);
                if (hoveredDistrictId === districtId) {
                    syncDistrictVisualState(districtId);
                    if (mapTooltip && !mapTooltip.hidden) {
                        mapTooltip.textContent = getTooltipLabel(districtId);
                    }
                }

                if (sumReqId !== summaryRequestId || selectedDistrictId !== districtId) {
                    return;
                }
                renderDistrictSummary(summary);
                if (
                    !activeSelectionHighlight ||
                    (activeSelectionHighlight.districtId === districtId &&
                        activeSelectionHighlight.scope === "district_latest")
                ) {
                    activeSelectionHighlight = buildLatestSelectionHighlight(districtId, summary);
                    syncDistrictVisualState(districtId);
                    renderMapAssessmentLabel();
                }
            })
            .catch(function () {
                if (sumReqId !== summaryRequestId || selectedDistrictId !== districtId) {
                    return;
                }
                showSectionError(
                    summarySectionEl,
                    "Latest Recorded District Assessment",
                    "Unable to process predictions or load latest district assessment."
                );
            });

        fetch("/api/districts/" + encodeURIComponent(districtId) + "/water-bodies")
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                if (wbReqId !== waterBodyRequestId || selectedDistrictId !== districtId) {
                    return;
                }
                renderWaterBodyList(data);
            })
            .catch(function () {
                if (wbReqId !== waterBodyRequestId || selectedDistrictId !== districtId) {
                    return;
                }
                showSectionError(
                    waterBodySectionEl,
                    "Water Body / Source",
                    "Unable to load sampling locations for this district."
                );
            });
    }

    function buildMapLayers(metadata) {
        const refW = metadata.projection.reference_width;
        const refH = metadata.projection.reference_height;

        mapVisualLayer.innerHTML = "";
        mapElement.innerHTML = "";
        districtById.clear();
        visualElementsById.clear();
        areaElements = [];

        metadata.districts.forEach(function (district) {
            districtById.set(district.district_id, district);

            const item = document.createElement("div");
            item.className = "district-item";
            item.dataset.districtId = String(district.district_id);
            item.style.left = ((district.x / refW) * 100).toFixed(4) + "%";
            item.style.top = ((district.y / refH) * 100).toFixed(4) + "%";
            item.style.width = ((district.width / refW) * 100).toFixed(4) + "%";
            item.style.height = ((district.height / refH) * 100).toFixed(4) + "%";

            const img = document.createElement("img");
            img.className = "district-img";
            img.src = district.image_path;
            img.alt = "";
            img.draggable = false;

            const tint = document.createElement("div");
            tint.className = "district-tint";
            tint.style.webkitMaskImage = 'url("' + district.image_path + '")';
            tint.style.maskImage = 'url("' + district.image_path + '")';

            item.appendChild(img);
            item.appendChild(tint);
            mapVisualLayer.appendChild(item);
            visualElementsById.set(district.district_id, item);
        });

        const sortedForHitOrder = metadata.districts.slice().sort(function (a, b) {
            return a.area_px - b.area_px;
        });

        sortedForHitOrder.forEach(function (district) {
            district.polygons.forEach(function (ring) {
                const area = document.createElement("area");
                area.shape = "poly";
                area.href = "#";
                area.alt = district.district_name;
                area.setAttribute("aria-label", district.district_name);
                area.dataset.districtId = String(district.district_id);
                area.dataset.refCoords = ring
                    .map(function (pt) {
                        return pt[0] + "," + pt[1];
                    })
                    .join(",");

                area.addEventListener("mouseenter", function (event) {
                    setHoveredDistrict(district.district_id, event);
                });

                area.addEventListener("mousemove", function (event) {
                    if (hoveredDistrictId === district.district_id) {
                        showTooltipAt(getTooltipLabel(district.district_id), event.clientX, event.clientY);
                    } else {
                        setHoveredDistrict(district.district_id, event);
                    }
                });

                area.addEventListener("mouseleave", function () {
                    if (hoveredDistrictId === district.district_id) {
                        setHoveredDistrict(null, null);
                    }
                });

                area.addEventListener("focus", function () {
                    setHoveredDistrict(district.district_id, null);
                });

                area.addEventListener("blur", function () {
                    if (hoveredDistrictId === district.district_id) {
                        setHoveredDistrict(null, null);
                    }
                });

                area.addEventListener("click", function (event) {
                    event.preventDefault();
                    selectDistrict(district.district_id);
                });

                area.addEventListener("keydown", function (event) {
                    if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        selectDistrict(district.district_id);
                    }
                });

                mapElement.appendChild(area);
                areaElements.push(area);
            });
        });

        mapHitImage.addEventListener("mouseleave", function () {
            setHoveredDistrict(null, null);
        });

        document.addEventListener("keydown", function (event) {
            if (event.key === "Escape") {
                hideTooltip();
            }
        });
    }

    function updateMapDimensionsAndAreaCoords() {
        if (!mapMetadata) {
            return;
        }

        const refW = mapMetadata.projection.reference_width;
        const refH = mapMetadata.projection.reference_height;
        const ratio = refW / refH;

        const availW = mapViewport.clientWidth;
        const availH = mapViewport.clientHeight;
        if (availW <= 0) {
            return;
        }

        let stageW = availW;
        let stageH = stageW / ratio;

        if (window.innerWidth > 960 && availH > 0 && stageH > availH) {
            stageH = availH;
            stageW = stageH * ratio;
        }

        stageW = Math.floor(stageW);
        stageH = Math.floor(stageH);

        mapStage.style.width = stageW + "px";
        mapStage.style.height = stageH + "px";

        const scaleX = stageW / refW;
        const scaleY = stageH / refH;

        areaElements.forEach(function (area) {
            const rawNumbers = area.dataset.refCoords.split(",");
            const scaled = [];
            for (let i = 0; i < rawNumbers.length; i += 2) {
                const x = Math.round(Number(rawNumbers[i]) * scaleX);
                const y = Math.round(Number(rawNumbers[i + 1]) * scaleY);
                scaled.push(x, y);
            }
            area.coords = scaled.join(",");
        });
    }

    function loadMapSummary() {
        fetch("/api/map/summary")
            .then(function (response) {
                if (!response.ok) {
                    throw new Error("HTTP " + response.status);
                }
                return response.json();
            })
            .then(function (data) {
                (data.districts || []).forEach(function (entry) {
                    if (!predictedDistrictIds.has(entry.district_id)) {
                        latestDistrictSummaryCache.set(entry.district_id, entry);
                    }
                });
                if (hoveredDistrictId !== null) {
                    syncDistrictVisualState(hoveredDistrictId);
                    if (mapTooltip && !mapTooltip.hidden) {
                        mapTooltip.textContent = getTooltipLabel(hoveredDistrictId);
                    }
                }
                if (
                    selectedDistrictId !== null &&
                    !predictedDistrictIds.has(selectedDistrictId) &&
                    (!activeSelectionHighlight || activeSelectionHighlight.scope === "district_latest")
                ) {
                    restoreSelectedDistrictToLatestAssessment();
                }
            })
            .catch(function () {
                if (mapLoadStatus) {
                    mapLoadStatus.textContent =
                        "Unable to load latest district classification summaries. Map remains neutral.";
                    mapLoadStatus.hidden = false;
                }
            });
    }

    // Load geographical metadata and district classification summary once on page load.
    fetch("images/districts/districts_metadata.json")
        .then(function (response) {
            if (!response.ok) {
                throw new Error("Failed to load map metadata (HTTP " + response.status + ")");
            }
            return response.json();
        })
        .then(function (metadata) {
            mapMetadata = metadata;
            buildMapLayers(metadata);
            updateMapDimensionsAndAreaCoords();
            loadMapSummary();

            if (typeof ResizeObserver === "function") {
                let resizeFrameId = null;
                const observer = new ResizeObserver(function () {
                    if (resizeFrameId !== null) {
                        cancelAnimationFrame(resizeFrameId);
                    }
                    resizeFrameId = requestAnimationFrame(function () {
                        resizeFrameId = null;
                        updateMapDimensionsAndAreaCoords();
                    });
                });
                observer.observe(mapViewport);
            } else {
                window.addEventListener("resize", updateMapDimensionsAndAreaCoords);
            }
        })
        .catch(function (error) {
            if (mapLoadStatus) {
                mapLoadStatus.textContent = "Unable to load Telangana district map: " + error.message;
                mapLoadStatus.hidden = false;
            }
        });
});
