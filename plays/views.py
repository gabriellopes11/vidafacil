from django.shortcuts import render, redirect
from django.db.models import Count
from .forms import PlayForm
from .models import Play
from .ai_model import predict_play_type
import os
from django.conf import settings


def upload_video(request):
    if request.method == 'POST':
        # recebe múltiplos vídeos do formulário
        videos = request.FILES.getlist('video')

        results = []
        for video in videos:
            # cria uma instância Play para cada vídeo
            play = Play(video=video)
            play.save()  # salva primeiro para gerar o caminho do arquivo

            # faz a predição usando o modelo IA
            play.result = predict_play_type(play.video.path)
            play.save()

            results.append(play)

        # renderiza a página de resultados com todos os vídeos
        return render(request, 'plays/result.html', {'plays': results})

    # se for GET, mostra o formulário
    form = PlayForm()
    return render(request, 'plays/upload.html', {'form': form})


def stats(request):
    total = Play.objects.count()
    counts = Play.objects.values('result').annotate(qtd=Count('result'))
    
    passe = next((c['qtd'] for c in counts if c['result'] == 'passe'), 0)
    corrida = next((c['qtd'] for c in counts if c['result'] == 'corrida'), 0)
    
    pct_passe = round((passe / total) * 100, 1) if total > 0 else 0
    pct_corrida = round((corrida / total) * 100, 1) if total > 0 else 0

    context = {
        'total': total,
        'passe': passe,
        'corrida': corrida,
        'pct_passe': pct_passe,
        'pct_corrida': pct_corrida,
    }

    return render(request, 'plays/stats.html', context)
