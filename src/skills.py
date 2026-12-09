"""Skills dictionary used for keyword-based skill extraction.

Each skill maps to a Java/Spark regex applied to lower-cased "title + description".
Patterns use custom boundaries so that e.g. "java" does not match "javascript".
"""

B = r"(?<![a-z0-9+#])"   # left boundary
E = r"(?![a-z0-9+#])"    # right boundary


def w(*alts):
    return B + "(?:" + "|".join(alts) + ")" + E


SKILLS = {
    # languages
    "Python": w("python"), "Java": w("java"), "JavaScript": w("javascript", "js"),
    "TypeScript": w("typescript"), "C#": w(r"c#", r"\.net", "dotnet", "asp\\.net"),
    "C++": w(r"c\+\+"), "C": w("c(?= language| programming)"), "Go": w("golang", "go(?= developer| engineer)"),
    "PHP": w("php"), "Ruby": w("ruby", "rails"), "Kotlin": w("kotlin"), "Swift": w("swift"),
    "Scala": w("scala"), "Rust": w("rust"), "Dart": w("dart"), "R": w("r(?= language| programming)", "rstudio"),
    "SQL": w("sql", "t-sql", "pl/sql"), "Bash": w("bash", "shell scripting"),
    # frontend / mobile
    "React": w("react", "react\\.js", "reactjs"), "Angular": w("angular"), "Vue": w("vue", "vue\\.js", "nuxt"),
    "Next.js": w("next\\.js", "nextjs"), "HTML/CSS": w("html5?", "css3?", "scss", "sass"),
    "Redux": w("redux"), "React Native": w("react native"), "Flutter": w("flutter"),
    "Android": w("android"), "iOS": w("ios"),
    # backend
    "Node.js": w("node\\.?js", "node"), "Django": w("django"), "Flask": w("flask"), "FastAPI": w("fastapi"),
    "Spring": w("spring", "spring boot"), "Laravel": w("laravel"), "Symfony": w("symfony"),
    "REST API": w("restful", "rest api", "rest-api"), "GraphQL": w("graphql"), "Microservices": w("microservices?"),
    "gRPC": w("grpc"),
    # data
    "PostgreSQL": w("postgres", "postgresql"), "MySQL": w("mysql"), "MongoDB": w("mongo", "mongodb"),
    "Redis": w("redis"), "Elasticsearch": w("elasticsearch", "elastic", "opensearch"),
    "Kafka": w("kafka"), "RabbitMQ": w("rabbitmq"), "Spark": w("spark", "pyspark"), "Airflow": w("airflow"),
    "Hadoop": w("hadoop", "hive"), "dbt": w("dbt"), "Snowflake": w("snowflake"), "BigQuery": w("bigquery"),
    "Databricks": w("databricks"), "Pandas": w("pandas", "numpy"), "Power BI": w("power ?bi"),
    "Tableau": w("tableau"), "Excel": w("excel", "google sheets"),
    "Machine Learning": w("machine learning", "ml", "scikit-learn", "sklearn"),
    "Deep Learning": w("deep learning", "pytorch", "tensorflow", "keras"), "NLP": w("nlp", "llm", "llms"),
    "Computer Vision": w("computer vision", "opencv"),
    # devops / cloud
    "AWS": w("aws", "amazon web services"), "Azure": w("azure"), "GCP": w("gcp", "google cloud"),
    "Docker": w("docker"), "Kubernetes": w("kubernetes", "k8s", "helm"), "Terraform": w("terraform"),
    "Ansible": w("ansible"), "CI/CD": w("ci/cd", "jenkins", "github actions", "gitlab ci"),
    "Linux": w("linux", "unix"), "Git": w("git", "github", "gitlab"), "Prometheus/Grafana": w("prometheus", "grafana"),
    # QA
    "Selenium": w("selenium"), "Cypress": w("cypress"), "Playwright": w("playwright"),
    "Manual testing": w("manual testing", "manual qa", "test cases?"), "Postman": w("postman"),
    "Test automation": w("test automation", "automation testing", "autotests?"),
    # design / product / business
    "Figma": w("figma"), "UI/UX": w("ui/ux", "ux", "ui"), "Photoshop": w("photoshop", "adobe"),
    "Jira": w("jira", "confluence"), "Agile/Scrum": w("agile", "scrum", "kanban"),
    "SEO": w("seo"), "Google Analytics": w("google analytics", "ga4"), "PPC/Ads": w("ppc", "google ads", "facebook ads"),
    "CRM": w("crm", "salesforce", "hubspot"), "1C/ERP": w("1c", "1с", "sap", "erp"), "B2B Sales": w("b2b"),
    "Recruiting": w("recruiting", "recruitment", "sourcing"),
    # languages / soft
    "English": w("english", "англійськ\\w*"), "Communication": w("communication", "комунікабельн\\w*"),
    "Teamwork": w("team player", "teamwork", "командн\\w*"),
}

ENTRY_PATTERN = (r"\b(?:students?|interns?|internships?|trainees?|no experience|without experience|"
                 r"no prior experience|entry[- ]level)\b|студент|стажув|стажер|без досвіду|з нуля")
