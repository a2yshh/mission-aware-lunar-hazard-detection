import csv


def load_craters(csv_path):
    """
    Load Crater Explorer detection CSV.

    X, Y = normalized center coordinates
    W, H = normalized width and height
    """

    craters = []

    with open(csv_path, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            x = float(row["X"])
            y = float(row["Y"])
            w = float(row["W"])
            h = float(row["H"])

            craters.append({
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "radius": min(w, h) / 2
            })

    return craters