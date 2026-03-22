import requests
import json

API_URL = "http://127.0.0.1:8000/predict"


def get_sample_data():
    return {
        "avganncount": 500,
        "avgdeathsperyear": 200,
        "incidencerate": 450,
        "medincome": 50000,
        "popest2015": 100000,
        "povertypercent": 12,
        "studypercap": 100,
        "binnedinc": "(45000, 60000]",
        "medianage": 38,
        "medianagemale": 36,
        "medianagefemale": 40,
        "geography": "urban",
        "percentmarried": 50,
        "pctnohs18_24": 10,
        "pcths18_24": 30,
        "pctsomecol18_24": 40,
        "pctbachdeg18_24": 20,
        "pcths25_over": 60,
        "pctbachdeg25_over": 25,
        "pctemployed16_over": 70,
        "pctunemployed16_over": 5,
        "pctprivatecoverage": 65,
        "pctprivatecoveragealone": 50,
        "pctempprivcoverage": 40,
        "pctpubliccoverage": 30,
        "pctpubliccoveragealone": 20,
        "pctwhite": 70,
        "pctblack": 15,
        "pctasian": 5,
        "pctotherrace": 10,
        "pctmarriedhouseholds": 55,
        "birthrate": 12
    }


def call_api(data):
    try:
        response = requests.post(API_URL, json=data)

        if response.status_code == 200:
            result = response.json()
            print("\nPrediction:", result["prediction"])
        else:
            print("\nError:", response.status_code)
            print(response.text)

    except requests.exceptions.ConnectionError:
        print("\nCannot connect to API. Make sure it is running.")
    except Exception as e:
        print("\nUnexpected error:", str(e))


if __name__ == "__main__":
    print("Calling API...\n")

    data = get_sample_data()

    print("Input JSON:")
    print(json.dumps(data, indent=2))

    call_api(data)