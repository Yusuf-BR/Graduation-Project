import pandas as pd
import json
from faiss_engine import build_faiss_index  # ✅ Import FAISS builder

# === Strategic recommendation with clear business actions ===
def strategic_recommendation(value, global_avg):
    if value >= global_avg * 1.2:
        return "🔥 Hot lead: Immediate priority for outreach. Strongly above-average potential."
    elif value >= global_avg * 1.05:
        return "✅ Warm lead: Good potential, recommended for proactive follow-up."
    elif value >= global_avg * 0.95:
        return "🔸 Average lead: Standard engagement advised."
    elif value >= global_avg * 0.8:
        return "⚠️ Below-average lead: Engage selectively."
    else:
        return "❄️ Cold lead: Deprioritize or monitor for future changes."

# === Build dynamic multi-layered questions with variations ===
def build_qa_pairs(row, avg_prob):
    base_pairs = []
    name, company, job_title, link = row['Name'], row['Company'], row['Job title'], row['Links']
    employees, industry, region = int(row['Number of employees']), row['Industry'], row['Region']
    country, company_size = row['Company Country'], row['Company Size']
    conv_prob = row['Conversion Probability']

    # Layer 1: Fact Lookup with variations
    base_pairs.extend([
        {"instruction": f"What is the conversion probability of {name}?", "input": "", "output": f"{name} at {company} has a conversion probability of {conv_prob:.2%}."},
        {"instruction": f"How likely is {name} to convert?", "input": "", "output": f"{name} at {company} has a conversion probability of {conv_prob:.2%}."},

        {"instruction": f"Which company does {name} work for?", "input": "", "output": f"{name} works for {company}."},
        {"instruction": f"Where does {name} work?", "input": "", "output": f"{name} works for {company}."},

        {"instruction": f"What is the role/title of {name}?", "input": "", "output": f"{name} holds the position of {job_title} at {company}."},
        {"instruction": f"What job does {name} have?", "input": "", "output": f"{name} holds the position of {job_title} at {company}."},

        {"instruction": f"Provide the LinkedIn profile of {name}.", "input": "", "output": f"You can view {name}'s LinkedIn profile here: {link}."},
        {"instruction": f"Where can I find {name}'s profile?", "input": "", "output": f"You can view {name}'s LinkedIn profile here: {link}."},

        {"instruction": f"How many employees are at {company}?", "input": "", "output": f"{company} employs approximately {employees} employees."},
        {"instruction": f"What is the employee count for {company}?", "input": "", "output": f"{company} employs approximately {employees} employees."},

        {"instruction": f"What industry is {company} operating in?", "input": "", "output": f"{company} operates in the {industry} sector."},
        {"instruction": f"What sector is {company} part of?", "input": "", "output": f"{company} operates in the {industry} sector."},

        {"instruction": f"Where is {company} located?", "input": "", "output": f"{company} is based in {country}, operating mainly in the {region} region."},
        {"instruction": f"In which region is {company} based?", "input": "", "output": f"{company} is based in {country}, operating mainly in the {region} region."}
    ])

    # Layer 2: Analysis
    position_vs_average = "above" if conv_prob > avg_prob else "below"
    base_pairs.append({"instruction": f"Is {name}'s conversion probability above or below average?", "input": "", "output": f"{name}'s conversion probability is {position_vs_average} the overall average."})

    # Layer 3: Strategic Recommendations
    recommendation = strategic_recommendation(conv_prob, avg_prob)
    base_pairs.append({"instruction": f"Should we prioritize {name} for outreach?", "input": "", "output": recommendation})

    # Layer 4: Size-based prioritization
    base_pairs.append({"instruction": f"Based on company size, should we adapt our strategy for {company}?", "input": "", "output": f"{company} is classified as a {company_size} company. Tailor engagement strategies accordingly."})

    return base_pairs

# === Generate region, industry, country insights ===
def generate_global_insights(df, avg_conversion):
    qa_pairs = []

    for region in df['Region'].dropna().unique():
        region_df = df[df['Region'] == region]
        region_avg = region_df['Conversion Probability'].mean()
        total_leads = region_df.shape[0]
        hot_leads = region_df[region_df['Conversion Probability'] > avg_conversion * 1.2].shape[0]
        qa_pairs.extend([
            {"instruction": f"What is the average conversion probability in {region}?", "input": "", "output": f"The average conversion probability in {region} is {region_avg:.2%}."},
            {"instruction": f"How well do leads convert in {region}?", "input": "", "output": f"The average conversion probability in {region} is {region_avg:.2%}."},

            {"instruction": f"How many leads are in {region}?", "input": "", "output": f"There are {total_leads} leads in {region}."},
            {"instruction": f"What is the total number of leads in {region}?", "input": "", "output": f"There are {total_leads} leads in {region}."},

            {"instruction": f"How many hot leads are in {region}?", "input": "", "output": f"There are {hot_leads} hot leads in {region}."},
            {"instruction": f"Number of high-potential leads in {region}?", "input": "", "output": f"There are {hot_leads} hot leads in {region}."}
        ])

    for industry in df['Industry'].dropna().unique():
        industry_df = df[df['Industry'] == industry]
        industry_avg = industry_df['Conversion Probability'].mean()
        total_leads = industry_df.shape[0]
        hot_leads = industry_df[industry_df['Conversion Probability'] > avg_conversion * 1.2].shape[0]
        qa_pairs.extend([
            {"instruction": f"What is the average conversion probability in the {industry} industry?", "input": "", "output": f"The average conversion probability in {industry} is {industry_avg:.2%}."},
            {"instruction": f"How good is the conversion rate for {industry}?", "input": "", "output": f"The average conversion probability in {industry} is {industry_avg:.2%}."},

            {"instruction": f"How many leads are in the {industry} industry?", "input": "", "output": f"There are {total_leads} leads in the {industry} industry."},
            {"instruction": f"What is the lead count in the {industry} sector?", "input": "", "output": f"There are {total_leads} leads in the {industry} industry."},

            {"instruction": f"How many hot leads are in the {industry} industry?", "input": "", "output": f"There are {hot_leads} hot leads in the {industry} industry."}
        ])

    for country in df['Company Country'].dropna().unique():
        country_df = df[df['Company Country'] == country]
        country_avg = country_df['Conversion Probability'].mean()
        qa_pairs.extend([
            {"instruction": f"What is the average conversion probability in {country}?", "input": "", "output": f"The average conversion probability in {country} is {country_avg:.2%}."},
            {"instruction": f"How well do leads convert in {country}?", "input": "", "output": f"The average conversion probability in {country} is {country_avg:.2%}."}
        ])

    return qa_pairs

# === Main enhanced Q&A generator with FAISS auto-build ===
def generate_professional_b2b_qa(input_csv_path, output_json_path):
    df = pd.read_csv(input_csv_path)
    qa_pairs = []
    avg_conversion = df['Conversion Probability'].mean()

    for _, row in df.iterrows():
        qa_pairs += build_qa_pairs(row, avg_conversion)

    qa_pairs += generate_global_insights(df, avg_conversion)

    # Save JSON
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"✅ Successfully created deep professional Q&A set at: {output_json_path}")
    build_faiss_index()
    print("✅ FAISS index has been rebuilt automatically.")
