import os
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR    = os.path.join(BASE_DIR, "app")
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

DEFAULT_DATASET = "Retail_Transactions_Dataset.csv"

PRODUCT_FREQ_CSV     = "product_freq.csv"
GLOBAL_RULES_CSV     = "global_rules.csv"
AISLE_MAP_CSV        = "aisle_map.csv"
COMPLEMENTARY_CSV    = "complementary_aisles.csv"
DATASET_SUMMARY_CSV  = "dataset_summary.csv"
UPLOADED_DATASET_CSV = "uploaded_dataset.csv"

CLASSIFIER_PKL = "classifier.pkl"

CHUNK_SIZE           = 50_000
TRAIN_SAMPLE_ROWS    = 150_000
MIN_PAIR_COUNT       = 20      
TOP_N_RULES_PRODUCT  = 10      

EXCLUDE_PRODUCTS = {"Toothpaste"}

RF_N_ESTIMATORS  = 100
RF_MAX_DEPTH     = 15
RF_RANDOM_STATE  = 42
TEST_SIZE        = 0.20

W_GLOBAL     = 3.0    
W_COMPLEMENT = 0.5    
DEFAULT_TOP_N = 8

# Domain knowledge 
STORE_TYPES = [
    "Supermarket", "Warehouse Club", "Specialty Store",
    "Department Store", "Pharmacy", "Convenience Store",
]

AISLE_MAP = {
    "Apple":"Produce","Banana":"Produce","Carrots":"Produce","Onions":"Produce",
    "Orange":"Produce","Potatoes":"Produce","Spinach":"Produce","Tomatoes":"Produce",
    "Milk":"Dairy & Eggs","Eggs":"Dairy & Eggs","Cheese":"Dairy & Eggs",
    "Butter":"Dairy & Eggs","Yogurt":"Dairy & Eggs","Ice Cream":"Dairy & Eggs",
    "Chicken":"Meat & Seafood","Beef":"Meat & Seafood","Salmon":"Meat & Seafood",
    "Shrimp":"Meat & Seafood","Tuna":"Meat & Seafood",
    "Bread":"Bakery & Grains","Cereal":"Bakery & Grains","Rice":"Bakery & Grains",
    "Pasta":"Bakery & Grains","Pancake Mix":"Bakery & Grains","Cereal Bars":"Bakery & Grains",
    "Ketchup":"Condiments & Sauces","Mustard":"Condiments & Sauces",
    "Mayonnaise":"Condiments & Sauces","BBQ Sauce":"Condiments & Sauces",
    "Vinegar":"Condiments & Sauces","Olive Oil":"Condiments & Sauces",
    "Honey":"Condiments & Sauces","Jam":"Condiments & Sauces",
    "Syrup":"Condiments & Sauces","Peanut Butter":"Condiments & Sauces",
    "Pickles":"Condiments & Sauces",
    "Coffee":"Beverages","Tea":"Beverages","Soda":"Beverages","Water":"Beverages",
    "Chips":"Snacks & Packaged","Canned Soup":"Snacks & Packaged",
    "Shampoo":"Personal Care","Soap":"Personal Care","Toothbrush":"Personal Care",
    "Deodorant":"Personal Care","Razors":"Personal Care",
    "Shaving Cream":"Personal Care","Hair Gel":"Personal Care",
    "Shower Gel":"Personal Care","Feminine Hygiene Products":"Personal Care",
    "Hand Sanitizer":"Health & Pharmacy",
    "Baby Wipes":"Baby & Kids","Diapers":"Baby & Kids",
    "Dish Soap":"Household Cleaning","Laundry Detergent":"Household Cleaning",
    "Cleaning Spray":"Household Cleaning","Tissues":"Household Cleaning",
    "Toilet Paper":"Household Cleaning","Paper Towels":"Household Cleaning",
    "Trash Bags":"Household Cleaning","Air Freshener":"Household Cleaning",
    "Sponges":"Household Cleaning","Cleaning Rags":"Household Cleaning",
    "Broom":"Household Cleaning","Mop":"Household Cleaning","Dustpan":"Household Cleaning",
    "Trash Cans":"Home & Garden","Bath Towels":"Home & Garden","Dishware":"Home & Garden",
    "Ironing Board":"Home & Garden","Garden Hose":"Home & Garden",
    "Plant Fertilizer":"Home & Garden","Lawn Mower":"Home & Garden",
    "Light Bulbs":"Electronics & Hardware","Extension Cords":"Electronics & Hardware",
    "Power Strips":"Electronics & Hardware","Iron":"Electronics & Hardware",
    "Vacuum Cleaner":"Electronics & Hardware",
    "Insect Repellent":"Outdoor & Seasonal",
}

COMPLEMENTARY_AISLES = {
    "Produce":               ["Dairy & Eggs", "Condiments & Sauces", "Meat & Seafood"],
    "Dairy & Eggs":          ["Bakery & Grains", "Produce", "Beverages"],
    "Meat & Seafood":        ["Condiments & Sauces", "Produce", "Bakery & Grains"],
    "Bakery & Grains":       ["Dairy & Eggs", "Condiments & Sauces", "Beverages"],
    "Condiments & Sauces":   ["Meat & Seafood", "Produce", "Bakery & Grains"],
    "Beverages":             ["Snacks & Packaged", "Bakery & Grains"],
    "Snacks & Packaged":     ["Beverages", "Condiments & Sauces"],
    "Personal Care":         ["Health & Pharmacy", "Household Cleaning"],
    "Household Cleaning":    ["Home & Garden", "Personal Care"],
    "Home & Garden":         ["Electronics & Hardware", "Household Cleaning"],
    "Electronics & Hardware":["Home & Garden", "Household Cleaning"],
    "Health & Pharmacy":     ["Personal Care", "Baby & Kids"],
    "Baby & Kids":           ["Health & Pharmacy", "Personal Care"],
    "Outdoor & Seasonal":    ["Home & Garden", "Electronics & Hardware"],
}
