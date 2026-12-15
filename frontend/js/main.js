document.addEventListener("DOMContentLoaded", function () {
    const toggleButton = document.getElementById("sidebarToggle");
    if (!toggleButton) {
        return;
    }

    const mobileQuery = window.matchMedia("(max-width: 720px)");

    function updateButtonState(isCollapsed) {
        toggleButton.setAttribute("aria-expanded", String(!isCollapsed));
        toggleButton.setAttribute(
            "aria-label",
            isCollapsed ? "Expand sidebar" : "Collapse sidebar"
        );
        toggleButton.innerHTML = isCollapsed ? "&raquo;" : "&laquo;";
    }

    function syncInitialState() {
        if (mobileQuery.matches) {
            const isExpanded = document.body.classList.contains("sidebar-expanded-mobile");
            updateButtonState(!isExpanded);
        } else {
            const isCollapsed = document.body.classList.contains("sidebar-collapsed");
            updateButtonState(isCollapsed);
        }
    }

    toggleButton.addEventListener("click", function () {
        if (mobileQuery.matches) {
            const isExpanded = document.body.classList.toggle("sidebar-expanded-mobile");
            updateButtonState(!isExpanded);
        } else {
            const isCollapsed = document.body.classList.toggle("sidebar-collapsed");
            updateButtonState(isCollapsed);
        }
    });

    mobileQuery.addEventListener("change", syncInitialState);
    syncInitialState();
});
