from django.db import models

class Play(models.Model):
    video = models.FileField(upload_to='videos/')
    result = models.CharField(max_length=20, blank=True, null=True)  # 'passe' ou 'corrida'
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Play {self.id} - {self.result or 'A analisar'}"


# Create your models here.
