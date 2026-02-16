document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("user-form");
  const loader = document.getElementById("loader");
  const resultsContainer = document.getElementById("results-container");
  const portfolioDetails = document.getElementById("portfolio-details");
  const portfolioSummary = document.getElementById("portfolio-summary");

  const ageInput = document.getElementById("age");
  const ageError = document.getElementById("age-error");

 // Function to validate user data
  function validateUserData(data) {
    // 1. Age
    if (data.age < 18) {
      return { valid: false, error: "❌ הגיל חייב להיות 18 ומעלה" };
    }
    if (data.age > 120) {
      return { valid: false, error: "❌ הגיל לא תקין (מקסימום 120)" };
    }

    // 2. Investment horizon
    if (data.horizon_years <= 0) {
      return { valid: false, error: "❌ אופק ההשקעה חייב להיות גדול מ-0 שנים" };
    }
    if (data.horizon_years > 50) {
      return { valid: false, error: "❌ אופק השקעה לא תקין (מקסימום 50 שנים)" };
    }

    // 3. Risk tolerance
    if (data.risk_tolerance_1_5 < 1 || data.risk_tolerance_1_5 > 5) {
      return { valid: false, error: "❌ רמת הסיכון חייבת להיות בין 1 ל-5" };
    }

    // 4. Monthly income 
    if (data.income_monthly_nis < 0) {
      return { valid: false, error: "❌ ההכנסה החודשית לא יכולה להיות שלילית" };
    }
    if (data.income_monthly_nis > 1000000) {
      return { valid: false, error: "❌ הכנסה חודשית לא סבירה (מקסימום 1,000,000 ₪)" };
    }

    // 5. Initial deposit amount
    if (data.amount_initial_nis < 0) {
      return { valid: false, error: "❌ סכום ההפקדה הראשוני לא יכול להיות שלילי" };
    }

    // 6. Monthly deposit amount
    if (data.amount_monthly_nis < 0) {
      return { valid: false, error: "❌ סכום ההפקדה החודשי לא יכול להיות שלילי" };
    }
    
    // 7. Indexed preference
    if (data.prefers_indexed !== 0 && data.prefers_indexed !== 1) {
      return { valid: false, error: "❌ העדפת מדדים חייבת להיות 0 (לא) או 1 (כן)" };
    }

    // 8. Foreign exposure preference
    if (data.foreign_exposure_pref_0_1 < 0 || data.foreign_exposure_pref_0_1 > 1) {
      return { valid: false, error: "❌ העדפת חשיפה לחו\"ל חייבת להיות בין 0 ל-1" };
    }

    // 9. ESG
    if (data.wants_esg !== 0 && data.wants_esg !== 1) {
      return { valid: false, error: "❌ העדפת ESG חייבת להיות 0 (לא) או 1 (כן)" };
    }

    // 10. Check for NaN or undefined values
    const hasNaN = Object.values(data).some(
      (val) => val === null || val === undefined || Number.isNaN(val)
    );
    if (hasNaN) {
      return {
        valid: false,
        error: "❌ אחד או יותר מהשדות מכיל ערך לא תקין. נא למלא את כל השדות.",
      };
    }
    // 11. At least one of the deposit amounts must be greater than 0
    if (data.amount_initial_nis <= 0 && data.amount_monthly_nis <= 0) {
      return {
        valid: false,
        error: "❌ יש להזין סכום הפקדה ראשוני או חודשי (או שניהם) הגדול מ-0 ₪.",
      };
    }
    // 12.  Annual Cap Validation 2025
    const annualCap = 81711; 
    const totalAnnualInvestment = data.amount_initial_nis + data.amount_monthly_nis * 12;

    if (totalAnnualInvestment > annualCap) {
      return {
        valid: false,
        error: `❌ סך ההפקדה השנתי (₪${totalAnnualInvestment.toLocaleString()}) חורג מהתקרה המותרת (₪${annualCap.toLocaleString()}).`,
      };
    }

    return { valid: true };
   
  }
  form.addEventListener("submit", async (event) => {
    event.preventDefault();


    ageError.textContent = "";
    portfolioDetails.innerHTML = "";
    ageInput.style.borderColor = "#d1d5db";

    
    loader.style.display = "block";
    resultsContainer.style.display = "none";

    const user_data = {
      age: parseInt(document.getElementById("age").value) || 0,
      horizon_years: parseInt(document.getElementById("horizon_years").value) || 0,
      risk_tolerance_1_5: parseInt(
        document.getElementById("risk_tolerance_1_5").value
      ) || 3,
      income_monthly_nis:
        parseInt(document.getElementById("income_monthly_nis").value) || 0,
      amount_initial_nis:
        parseInt(document.getElementById("amount_initial_nis").value) || 0,
      amount_monthly_nis:
        parseInt(document.getElementById("amount_monthly_nis").value) || 0,
      prefers_indexed:
        parseInt(document.getElementById("prefers_indexed").value) || 0,
      foreign_exposure_pref_0_1:
        parseFloat(
          document.getElementById("foreign_exposure_pref_0_1").value
        ) || 0.5,
      wants_esg: parseInt(document.getElementById("wants_esg").value) || 0,
      prefer_single_company: document.getElementById("prefer_single_company")
        .checked
        ? 1
        : 0,
    };

    
    const validation = validateUserData(user_data);

    if (!validation.valid) {
      loader.style.display = "none";

      const msg = validation.error || "";

      if (
        msg.includes("הגיל חייב להיות") ||
        msg.includes("הגיל לא תקין")
      ) {
        ageError.textContent = msg.replace("❌ ", "");
        ageInput.style.borderColor = "#b91c1c";
       
        resultsContainer.style.display = "none";
      } else {
       
        resultsContainer.style.display = "block";
        portfolioDetails.innerHTML = `<p class="error-box">${msg}</p>`;
      }
      return;
    }

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(user_data),
      });

      if (!response.ok) {
        throw new Error(`שגיאת שרת: ${response.status}`);
      }

      const portfolio = await response.json();

      loader.style.display = "none";
      resultsContainer.style.display = "block";

      if (!Array.isArray(portfolio) || portfolio.length === 0) {
        portfolioDetails.innerHTML =
          "<p>לא נמצאו המלצות מתאימות לפרופיל שלך.</p>";
        portfolioSummary.innerHTML = "";
        return;
      }

      let html = "";
      let companies = new Set();

      portfolio.forEach((fund) => {
        companies.add(fund.company);

        let yield_3y_display = "N/A";
        if (fund.yield_36m && !isNaN(fund.yield_36m)) {
          yield_3y_display = `${fund.yield_36m.toFixed(2)}%`;
        }

        html += `
          <div class="fund">
            <div class="fund-header">
              <h3>${fund.fund_name}</h3>
              <span>${fund.allocation_pct}%</span>
            </div>
            <div class="fund-details">
              <strong>חברה:</strong> ${fund.company}<br>
              <strong>קטגוריית סיכון:</strong> ${fund.risk_bucket} (ציון: ${fund.risk_score.toFixed(
          1
        )})<br>
              <strong>מדד שארפ (12ח'):</strong> ${fund.sharpe.toFixed(
                2
              )} |
              <strong>תשואה (3ש'):</strong> ${yield_3y_display}
            </div>
          </div>
        `;
      });

      portfolioDetails.innerHTML = html;
      portfolioSummary.innerHTML = `
        <p>התיק מורכב מ-<strong>${portfolio.length}</strong> קרנות ב-<strong>${
        companies.size
      }</strong> חברות שונות.</p>
      `;
    } catch (error) {
      loader.style.display = "none";
      resultsContainer.style.display = "block";
      portfolioDetails.innerHTML = `<p class="error-box">❌ אירעה שגיאה בתקשורת עם השרת: ${
        error.message
      }</p>`;
      console.error("Error fetching prediction:", error);
    }
  });
});