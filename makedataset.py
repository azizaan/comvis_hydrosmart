import shutil, os
for g in "ABC":
    os.makedirs(f"pack/hasil/{g}", exist_ok=True)
    shutil.copytree(f"hasil/{g}/01_resize", f"pack/hasil/{g}/01_resize", dirs_exist_ok=True)
shutil.copy("fitur_ABC.csv", "pack/")
shutil.make_archive("data_retinanet", "zip", "pack")