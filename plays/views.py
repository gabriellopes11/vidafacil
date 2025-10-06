from django.shortcuts import render, redirect
from .forms import PlayForm
from .models import Play
from .ai_model import predict_play_type  # função que faremos já já

def upload_video(request):
    if request.method == 'POST':
        form = PlayForm(request.POST, request.FILES)
        if form.is_valid():
            play = form.save(commit=False)
            play.result = predict_play_type(play.video.path)  # usa o novo modelo
            play.save()
            return render(request, 'plays/result.html', {'play': play})
    else:
        form = PlayForm()
    return render(request, 'plays/upload.html', {'form': form})

    from django.db.models import Count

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


# Create your views here.
