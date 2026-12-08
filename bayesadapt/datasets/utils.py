def letters_to_classes(classes):
    num_classes = len(classes)
    if num_classes > 26:
        raise ValueError("Number of classes exceeds 26, cannot assign letters A-Z.")
    letters = [chr(ord("A") + index) for index in range(num_classes)]
    return dict(zip(letters, classes))

def construct_choices_string(classes):
    letters_to_class = letters_to_classes(classes)
    choices = [f"{letter}) {class_name}" for letter, class_name in letters_to_class.items()]
    return "\n".join(choices)
